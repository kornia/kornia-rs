//! Submaps: one active TSDF submap per agent, spawned by a per-agent
//! policy, moved rigidly by loop closure, queried as a union.
//!
//! Every submap has its own block index; voxel pages come from one shared
//! arena. Each agent alone writes its submaps, and a batch is applied in
//! `(stamp, agent)` order (sensors of a step in ascending id), so the
//! submap bytes do not depend on how the agents' steps interleave.

use kornia_algebra::{Mat3F64, Vec3F64};
use kornia_image::Image;

use super::alloc::{prepare_composed, Obs};
use super::integrate::integrate_step;
use super::mesh::{extract_view, update_cache, BlockMeshCache, MeshParams, MeshUpdateStats};
use super::raycast::{
    check_raycast, core_params_composed, level_out, maps_out, raycast_views, RayOut, RaycastMaps,
    RaycastParams,
};
use super::sensor::{check_observation, DepthRef, PinholeSensor};
#[cfg(test)]
use super::volume::content_hash;
use super::volume::{BlockIndex, Pools, VolumeRef};
use super::workspace::TsdfWorkspace;
use super::{
    check_fp_env, check_pose, rigid_from_pose, AgentId, IntegrateStats, PoolGrowth, SensorId,
    SubmapId, TsdfError, TsdfLayout, TsdfParams, MAX_BLOCKS,
};
use crate::camera::PinholeCamera;
use crate::mesh::TriangleMesh;
use crate::pose::Pose3d;
use crate::registration::RgbdPyramid;
use kornia_image::ImageSize;

/// One sensor of a rig.
#[derive(Debug, Clone)]
pub struct RigSensor {
    /// Id, unique within the rig.
    pub id: SensorId,
    /// The sensor.
    pub sensor: PinholeSensor,
    /// Sensor pose in the agent's body frame.
    pub body_from_sensor: Pose3d,
}

/// An agent's sensors, sorted by id.
#[derive(Debug, Clone)]
pub struct SensorRig {
    sensors: Vec<RigSensor>,
}

impl SensorRig {
    /// Validates a rig.
    ///
    /// # Arguments
    ///
    /// * `sensors` - The sensors, any order.
    ///
    /// # Returns
    ///
    /// The rig, sensors sorted by id.
    ///
    /// # Errors
    ///
    /// [`TsdfError::DuplicateSensor`] or [`TsdfError::InvalidTransform`].
    pub fn new(mut sensors: Vec<RigSensor>) -> Result<Self, TsdfError> {
        sensors.sort_unstable_by_key(|s| s.id);
        if let Some(w) = sensors.windows(2).find(|w| w[0].id == w[1].id) {
            return Err(TsdfError::DuplicateSensor(w[0].id));
        }
        for s in &sensors {
            check_pose(&s.body_from_sensor)?;
        }
        Ok(Self { sensors })
    }

    /// The sensors.
    ///
    /// # Returns
    ///
    /// The sensors, ascending id.
    pub fn sensors(&self) -> &[RigSensor] {
        &self.sensors
    }

    /// A sensor by id.
    ///
    /// # Arguments
    ///
    /// * `id` - Sensor id.
    ///
    /// # Returns
    ///
    /// The sensor, `None` if it is not in the rig.
    pub fn get(&self, id: SensorId) -> Option<&RigSensor> {
        self.sensors
            .binary_search_by_key(&id, |s| s.id)
            .ok()
            .map(|i| &self.sensors[i])
    }
}

/// One sensor's image in an [`AgentStep`].
#[derive(Clone, Copy)]
pub struct SensorFrame<'a> {
    /// Sensor of the agent's rig.
    pub sensor: SensorId,
    /// Depth image of the sensor's size.
    pub depth: DepthRef<'a>,
    /// Registered colour.
    pub color: Option<&'a Image<u8, 3>>,
}

/// One agent's measurements at one stamp.
#[derive(Clone, Copy)]
pub struct AgentStep<'a> {
    /// The agent.
    pub agent: AgentId,
    /// Stamp; strictly increasing per agent.
    pub stamp: u64,
    /// Body pose in the world frame.
    pub world_from_body: Pose3d,
    /// Frames, at most one per sensor, any order (applied by ascending id).
    pub frames: &'a [SensorFrame<'a>],
}

/// Frame of a newly spawned submap.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SubmapFrame {
    /// Identity rotation, origin at the body position.
    #[default]
    TranslationAtSpawn,
    /// The body pose of the spawning step.
    BodyAtSpawn,
}

/// When an agent starts a new submap (checked in `f64` before each step,
/// from the agent's own steps). `u32::MAX`, `f64::INFINITY` and
/// `usize::MAX` disable a criterion.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpawnPolicy {
    /// Steps per submap, `>= 1`.
    pub max_steps: u32,
    /// Body travel since the spawn (metres), `>= 0`, measured in the
    /// submap frame, so moving the submap does not count; travel `>=` the
    /// limit spawns.
    pub max_translation: f64,
    /// Body rotation since the spawn (radians), in `[0, pi]`; rotation
    /// `>=` the limit spawns, so `0` spawns every step.
    pub max_rotation: f64,
    /// Blocks per submap, `>= 1`.
    pub max_blocks: usize,
    /// Frame of a new submap.
    pub frame: SubmapFrame,
}

impl Default for SpawnPolicy {
    /// Never spawn after the first submap.
    fn default() -> Self {
        Self {
            max_steps: u32::MAX,
            max_translation: f64::INFINITY,
            max_rotation: f64::INFINITY,
            max_blocks: usize::MAX,
            frame: SubmapFrame::default(),
        }
    }
}

/// [`SubmapTsdf`] parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct SubmapParams {
    /// Grid geometry shared by every submap.
    pub layout: TsdfLayout,
    /// Voxel parameters; `block_capacity` is each submap's initial block
    /// reservation under [`PoolGrowth::Geometric`], its hard cap under
    /// [`PoolGrowth::Fixed`].
    pub volume: TsdfParams,
    /// Voxel pages of the shared arena.
    pub arena_blocks: usize,
    /// Submap slots (preallocated).
    pub max_submaps: usize,
}

/// A submap's pose for [`SubmapTsdf::set_submap_poses`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SubmapPose {
    /// Submap.
    pub id: SubmapId,
    /// Its new pose in the world frame.
    pub world_from_submap: Pose3d,
}

/// Which submaps a query covers.
#[derive(Debug, Clone, Copy)]
pub enum SubmapFilter<'a> {
    /// Every submap.
    All,
    /// The submaps of these agents.
    Agents(&'a [AgentId]),
    /// These submaps.
    Submaps(&'a [SubmapId]),
}

impl SubmapFilter<'_> {
    pub(crate) fn matches(&self, id: SubmapId) -> bool {
        match self {
            Self::All => true,
            Self::Agents(a) => a.contains(&id.agent),
            Self::Submaps(s) => s.contains(&id),
        }
    }
}

/// Result of one [`SubmapTsdf::integrate`] step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StepReport {
    /// Submap the step went into.
    pub submap: SubmapId,
    /// The step spawned that submap.
    pub spawned: bool,
    /// Integration counters.
    pub stats: IntegrateStats,
}

/// Result of [`SubmapTsdf::integrate_batch`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BatchReport {
    /// Steps applied.
    pub steps: usize,
    /// Submaps spawned.
    pub spawned: usize,
    /// Summed integration counters.
    pub stats: IntegrateStats,
}

/// Memory held, see [`SubmapTsdf::memory_bytes`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryReport {
    /// Bytes held: host memory for [`SubmapTsdf`], device memory for its
    /// CUDA twin.
    pub bytes: usize,
    /// Allocated blocks.
    pub blocks: usize,
}

/// One mesh cache per submap, see [`SubmapTsdf::update_mesh_cache`].
#[derive(Debug, Default)]
pub struct SubmapMeshCache {
    caches: Vec<BlockMeshCache>,
}

impl SubmapMeshCache {
    /// An empty cache.
    ///
    /// # Returns
    ///
    /// The cache; each submap's slab grows on its first updates.
    pub fn new() -> Self {
        Self::default()
    }

    /// An empty cache with a slab reserved for each of `submaps` submap
    /// slots. Updates within those capacities, with a workspace reserved
    /// for as many blocks ([`TsdfWorkspace::reserve`]), never allocate,
    /// also for a submap spawned later.
    ///
    /// # Arguments
    ///
    /// * `submaps` - Submap slots (the map's [`SubmapParams::max_submaps`]).
    /// * `vertices` - Vertex capacity of each slab.
    /// * `triangles` - Triangle capacity of each slab.
    /// * `blocks` - Block capacity of each slab.
    ///
    /// # Returns
    ///
    /// The cache.
    pub fn with_capacity(submaps: usize, vertices: usize, triangles: usize, blocks: usize) -> Self {
        Self {
            caches: (0..submaps)
                .map(|_| BlockMeshCache::with_capacity(vertices, triangles, blocks))
                .collect(),
        }
    }

    /// Writes the cached meshes of the selected submaps in the world frame
    /// (ascending submap id, `v_w = R v + t`, `n_w = R n`).
    ///
    /// # Arguments
    ///
    /// * `map` - The map the cache was updated from (for the poses).
    /// * `filter` - Submaps to write.
    /// * `mesh` - Output mesh (cleared first).
    ///
    /// # Returns
    ///
    /// `Ok(())` once `mesh` holds the meshes.
    ///
    /// # Errors
    ///
    /// [`TsdfError::UnknownAgent`], [`TsdfError::UnknownSubmap`],
    /// [`TsdfError::MeshTooLarge`], [`TsdfError::InvalidTransform`],
    /// [`TsdfError::FpEnvironment`]; on error the content of `mesh` is
    /// unspecified.
    pub fn write_into(
        &self,
        map: &SubmapTsdf,
        filter: SubmapFilter<'_>,
        mesh: &mut TriangleMesh,
    ) -> Result<(), TsdfError> {
        self.write_book(&map.book, filter, mesh)
    }

    /// [`SubmapMeshCache::write_into`] from a map's bookkeeping.
    pub(crate) fn write_book<I: SlotIndex>(
        &self,
        book: &Book<I>,
        filter: SubmapFilter<'_>,
        mesh: &mut TriangleMesh,
    ) -> Result<(), TsdfError> {
        check_fp_env()?;
        book.check_filter(&filter)?;
        mesh.clear();
        for &slot in &book.live {
            let h = &book.headers[slot as usize];
            if !filter.matches(h.id) {
                continue;
            }
            if let Some(c) = self.caches.get(slot as usize) {
                let xf = rigid_from_pose(&h.world_from_submap)?;
                c.append_to(mesh, Some(&xf))?;
            }
        }
        Ok(())
    }

    /// The cache of slot `slot`.
    pub(crate) fn slot_cache(&mut self, slot: usize) -> &mut BlockMeshCache {
        if self.caches.len() <= slot {
            self.caches.resize_with(slot + 1, BlockMeshCache::default);
        }
        &mut self.caches[slot]
    }
}

/// A submap slot's block index as the bookkeeping sees it: the host
/// `BlockIndex`, or the block count of a device index.
pub(crate) trait SlotIndex {
    /// An empty index for `capacity` blocks.
    fn with_capacity(capacity: usize) -> Self;
    /// Allocated blocks.
    fn len(&self) -> usize;
}

impl SlotIndex for BlockIndex {
    fn with_capacity(capacity: usize) -> Self {
        BlockIndex::with_capacity(capacity)
    }

    fn len(&self) -> usize {
        BlockIndex::len(self)
    }
}

/// A submap slot.
#[derive(Debug, Clone)]
pub(crate) struct Header<I> {
    pub(crate) id: SubmapId,
    pub(crate) index: I,
    pub(crate) world_from_submap: Pose3d,
    steps: u32,
}

impl<I: SlotIndex> Header<I> {
    /// A free slot with a hash for `capacity` blocks.
    fn new(capacity: usize) -> Self {
        Self {
            id: SubmapId {
                agent: AgentId(0),
                seq: 0,
            },
            index: I::with_capacity(capacity),
            world_from_submap: Pose3d::IDENTITY,
            steps: 0,
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct Agent {
    id: AgentId,
    pub(crate) rig: SensorRig,
    spawn: SpawnPolicy,
    active: Option<u32>,
    next_seq: u32,
    last_stamp: Option<u64>,
    /// Body pose in the active submap at its spawn.
    spawn_in_submap: Pose3d,
}

/// Where a step goes, decided before it is applied.
#[derive(Debug, Clone, Copy)]
pub(crate) struct StepPlan {
    /// Index into `agents`.
    pub(crate) agent: usize,
    /// Header slot.
    pub(crate) slot: usize,
    /// The step spawns the slot's submap.
    spawn: bool,
    /// The slot was pushed for this step (popped if the step fails).
    pushed: bool,
    world_from_submap: Pose3d,
    submap_from_body: Pose3d,
}

/// Observation `s` (fold order `order`) of a planned step of the agent
/// with rig `rig`: its pose in the submap is `submap_from_body ∘
/// body_from_sensor`.
pub(crate) fn observation<'a>(
    rig: &'a SensorRig,
    plan: &StepPlan,
    step: &AgentStep<'a>,
    order: &[u32],
    s: usize,
) -> Result<Obs<'a>, TsdfError> {
    let f = &step.frames[order[s] as usize];
    let rs = rig
        .get(f.sensor)
        .ok_or(TsdfError::UnknownSensor(f.sensor))?;
    let volume_from_sensor = plan.submap_from_body.compose(&rs.body_from_sensor);
    prepare_composed(&rs.sensor, &volume_from_sensor, f.depth, f.color)
}

/// The bookkeeping of a submap map, shared by [`SubmapTsdf`] and its CUDA
/// twin: agents, submap slots, poses and the spawn policy. `I` is a slot's
/// block index.
#[derive(Debug, Clone)]
pub(crate) struct Book<I> {
    pub(crate) params: SubmapParams,
    pub(crate) headers: Vec<Header<I>>,
    pub(crate) live: Vec<u32>,
    pub(crate) agents: Vec<Agent>,
}

impl<I: SlotIndex> Book<I> {
    /// Validates `params` and preallocates the slots.
    pub(crate) fn new(params: SubmapParams) -> Result<Self, TsdfError> {
        params.volume.validate()?;
        let bad = |field: &'static str, value: f64| TsdfError::InvalidParameter { field, value };
        if params.arena_blocks == 0 || params.arena_blocks > MAX_BLOCKS {
            return Err(bad("arena_blocks", params.arena_blocks as f64));
        }
        if params.max_submaps == 0 || params.max_submaps > u32::MAX as usize {
            return Err(bad("max_submaps", params.max_submaps as f64));
        }
        let n = params.max_submaps;
        let mut headers = Vec::new();
        let mut live = Vec::new();
        if headers.try_reserve_exact(n).is_err() || live.try_reserve_exact(n).is_err() {
            return Err(bad("max_submaps", n as f64));
        }
        let cap = params.volume.block_capacity;
        headers.extend((0..n).map(|_| Header::new(cap)));
        Ok(Self {
            headers,
            live,
            agents: Vec::new(),
            params,
        })
    }

    pub(crate) fn add_agent(
        &mut self,
        agent: AgentId,
        rig: SensorRig,
        spawn: SpawnPolicy,
    ) -> Result<(), TsdfError> {
        let at = match self.agents.binary_search_by_key(&agent, |a| a.id) {
            Ok(_) => return Err(TsdfError::DuplicateAgent(agent)),
            Err(i) => i,
        };
        let bad =
            |field: &'static str, value: f64| Err(TsdfError::InvalidParameter { field, value });
        if spawn.max_steps == 0 {
            return bad("max_steps", 0.0);
        }
        if spawn.max_translation.is_nan() || spawn.max_translation < 0.0 {
            return bad("max_translation", spawn.max_translation);
        }
        let rot = spawn.max_rotation;
        if !(rot == f64::INFINITY || (0.0..=std::f64::consts::PI).contains(&rot)) {
            return bad("max_rotation", rot);
        }
        if spawn.max_blocks == 0 {
            return bad("max_blocks", 0.0);
        }
        self.agents.insert(
            at,
            Agent {
                id: agent,
                rig,
                spawn,
                active: None,
                next_seq: 0,
                last_stamp: None,
                spawn_in_submap: Pose3d::IDENTITY,
            },
        );
        Ok(())
    }

    fn agent_index(&self, agent: AgentId) -> Result<usize, TsdfError> {
        self.agents
            .binary_search_by_key(&agent, |a| a.id)
            .map_err(|_| TsdfError::UnknownAgent(agent))
    }

    pub(crate) fn slot_of(&self, id: SubmapId) -> Option<usize> {
        self.live
            .binary_search_by_key(&id, |&s| self.headers[s as usize].id)
            .ok()
            .map(|i| self.live[i] as usize)
    }

    pub(crate) fn check_filter(&self, filter: &SubmapFilter<'_>) -> Result<(), TsdfError> {
        match filter {
            SubmapFilter::All => Ok(()),
            SubmapFilter::Agents(a) => a
                .iter()
                .try_for_each(|&id| self.agent_index(id).map(|_| ())),
            SubmapFilter::Submaps(s) => s.iter().try_for_each(|&id| {
                self.slot_of(id)
                    .map(|_| ())
                    .ok_or(TsdfError::UnknownSubmap(id))
            }),
        }
    }

    /// Static checks of a step (nothing mutated).
    pub(crate) fn validate_step(&self, step: &AgentStep<'_>) -> Result<(), TsdfError> {
        let a = &self.agents[self.agent_index(step.agent)?];
        if let Some(last) = a.last_stamp
            && step.stamp <= last
        {
            return Err(TsdfError::StaleStamp {
                agent: step.agent,
                last,
                got: step.stamp,
            });
        }
        check_pose(&step.world_from_body)?;
        for (i, f) in step.frames.iter().enumerate() {
            let rs = a
                .rig
                .get(f.sensor)
                .ok_or(TsdfError::UnknownSensor(f.sensor))?;
            if step.frames[..i].iter().any(|g| g.sensor == f.sensor) {
                return Err(TsdfError::DuplicateSensor(f.sensor));
            }
            check_observation(&rs.sensor, &f.depth, f.color)?;
        }
        Ok(())
    }

    /// Spawn decision for `a`, whose active submap is `h`, before a step
    /// with body pose `submap_from_body` in that submap.
    fn should_spawn(a: &Agent, h: &Header<I>, submap_from_body: &Pose3d) -> bool {
        let p = &a.spawn;
        let s = &a.spawn_in_submap;
        let travel = || {
            let d = submap_from_body.translation - s.translation;
            // scaled so tiny or huge components neither underflow nor overflow
            let m = d.x.abs().max(d.y.abs()).max(d.z.abs());
            if m == 0.0 || m.is_infinite() {
                return m;
            }
            let (x, y, z) = (d.x / m, d.y / m, d.z / m);
            m * (x * x + y * y + z * z).sqrt()
        };
        // angle of R_s^T R by atan2, the trace's 1 taken as its mean column
        // norm: a repeated near-tolerance pose reads as zero
        let rotated = || {
            let r = s.rotation.transpose() * submap_from_body.rotation;
            let (x, y, z) = (r.x_axis, r.y_axis, r.z_axis);
            let sin = Vec3F64::new(y.z - z.y, z.x - x.z, x.y - y.x).length() / 2.0;
            let scale = (x.length() + y.length() + z.length()) / 3.0;
            let cos = (x.x + y.y + z.z - scale) / 2.0;
            p.max_rotation == 0.0 || sin.atan2(cos) >= p.max_rotation
        };
        h.steps >= p.max_steps
            || (p.max_translation.is_finite() && travel() >= p.max_translation)
            || (p.max_rotation.is_finite() && rotated())
            || h.index.len() >= p.max_blocks
    }

    /// Plans a validated step: its slot (the next free one on a spawn) and
    /// frames. Fails before anything observable changes.
    pub(crate) fn plan(&mut self, step: &AgentStep<'_>) -> Result<StepPlan, TsdfError> {
        let ai = self.agent_index(step.agent)?;
        let a = &self.agents[ai];
        if let Some(slot) = a.active {
            let slot = slot as usize;
            let h = &self.headers[slot];
            let world_from_submap = h.world_from_submap;
            let submap_from_body = world_from_submap.inverse().compose(&step.world_from_body);
            if !Self::should_spawn(a, h, &submap_from_body) {
                return Ok(StepPlan {
                    agent: ai,
                    slot,
                    spawn: false,
                    pushed: false,
                    world_from_submap,
                    submap_from_body,
                });
            }
        }
        let world_from_submap = match a.spawn.frame {
            SubmapFrame::TranslationAtSpawn => {
                Pose3d::new(Mat3F64::IDENTITY, step.world_from_body.translation)
            }
            SubmapFrame::BodyAtSpawn => step.world_from_body,
        };
        // the pose meshing and raycasting will convert, as set_submap_poses
        rigid_from_pose(&world_from_submap)?;
        let slot = self.live.len();
        let pushed = slot == self.headers.len();
        if pushed {
            if self.params.volume.growth == PoolGrowth::Fixed {
                return Err(TsdfError::TooManySubmaps {
                    max: self.headers.len(),
                });
            }
            self.headers
                .push(Header::new(self.params.volume.block_capacity));
        }
        Ok(StepPlan {
            agent: ai,
            slot,
            spawn: true,
            pushed,
            world_from_submap,
            submap_from_body: world_from_submap.inverse().compose(&step.world_from_body),
        })
    }

    /// Fills `order` with the step's frame indices by ascending sensor id.
    pub(crate) fn order_frames(step: &AgentStep<'_>, order: &mut Vec<u32>) {
        order.clear();
        order.extend(0..step.frames.len() as u32);
        order.sort_unstable_by_key(|&i| step.frames[i as usize].sensor);
    }

    /// Records a step's outcome: commits it, or on failure drops a slot
    /// pushed for it.
    pub(crate) fn finish(
        &mut self,
        plan: &StepPlan,
        step: &AgentStep<'_>,
        res: Result<IntegrateStats, TsdfError>,
    ) -> Result<StepReport, TsdfError> {
        match res {
            Ok(stats) => Ok(self.commit(plan, step, stats)),
            Err(e) => {
                if plan.pushed {
                    self.headers.pop();
                }
                Err(e)
            }
        }
    }

    /// Records an applied step.
    fn commit(
        &mut self,
        plan: &StepPlan,
        step: &AgentStep<'_>,
        stats: IntegrateStats,
    ) -> StepReport {
        let slot = plan.slot;
        let a = &mut self.agents[plan.agent];
        if plan.spawn {
            let h = &mut self.headers[slot];
            h.id = SubmapId {
                agent: a.id,
                seq: a.next_seq,
            };
            h.world_from_submap = plan.world_from_submap;
            h.steps = 0;
            a.next_seq += 1;
            a.active = Some(slot as u32);
            a.spawn_in_submap = plan.submap_from_body;
            let id = h.id;
            let headers = &self.headers;
            let at = self.live.partition_point(|&s| headers[s as usize].id < id);
            self.live.insert(at, slot as u32);
        }
        let h = &mut self.headers[slot];
        h.steps += 1;
        a.last_stamp = Some(step.stamp);
        StepReport {
            submap: h.id,
            spawned: plan.spawn,
            stats,
        }
    }

    /// Validates a batch, orders it by `(stamp, agent)` in `order` and
    /// applies each step with `apply`.
    pub(crate) fn batch<S>(
        storage: &mut S,
        book: impl Fn(&mut S) -> &mut Self,
        order: &mut Vec<usize>,
        steps: &[AgentStep<'_>],
        mut apply: impl FnMut(&mut S, &AgentStep<'_>) -> Result<StepReport, TsdfError>,
    ) -> Result<BatchReport, TsdfError> {
        let batch = |index: usize, e: TsdfError| TsdfError::Batch {
            index,
            source: Box::new(e),
        };
        for (i, s) in steps.iter().enumerate() {
            book(storage).validate_step(s).map_err(|e| batch(i, e))?;
        }
        order.clear();
        order.extend(0..steps.len());
        order.sort_unstable_by_key(|&i| (steps[i].stamp, steps[i].agent));
        for w in order.windows(2) {
            let (a, b) = (&steps[w[0]], &steps[w[1]]);
            if (a.stamp, a.agent) == (b.stamp, b.agent) {
                let e = TsdfError::DuplicateStep {
                    agent: b.agent,
                    stamp: b.stamp,
                };
                return Err(batch(w[1], e));
            }
        }
        let mut report = BatchReport {
            steps: 0,
            spawned: 0,
            stats: IntegrateStats::default(),
        };
        for &i in order.iter() {
            let r = apply(storage, &steps[i]).map_err(|e| batch(i, e))?;
            report.steps += 1;
            report.spawned += r.spawned as usize;
            report.stats.accumulate(&r.stats);
        }
        Ok(report)
    }

    pub(crate) fn set_submap_poses(&mut self, poses: &[SubmapPose]) -> Result<(), TsdfError> {
        for p in poses {
            self.slot_of(p.id).ok_or(TsdfError::UnknownSubmap(p.id))?;
            check_pose(&p.world_from_submap)?;
            rigid_from_pose(&p.world_from_submap)?;
        }
        for p in poses {
            if let Some(s) = self.slot_of(p.id) {
                self.headers[s].world_from_submap = p.world_from_submap;
            }
        }
        Ok(())
    }

    pub(crate) fn submap_ids(&self) -> impl Iterator<Item = SubmapId> + '_ {
        self.live.iter().map(|&s| self.headers[s as usize].id)
    }

    pub(crate) fn active_submap(&self, agent: AgentId) -> Option<SubmapId> {
        let a = &self.agents[self.agent_index(agent).ok()?];
        a.active.map(|s| self.headers[s as usize].id)
    }
}

/// A multi-agent map of TSDF submaps over one shared voxel arena.
///
/// Each agent integrates into its own active submap; a [`SpawnPolicy`]
/// starts a new one. Loop closure moves submaps with
/// [`SubmapTsdf::set_submap_poses`] (poses from any optimiser, e.g.
/// [`crate::pgo`]); queries (mesh, raycast) cover a [`SubmapFilter`] of
/// the union, each submap in its own pose. Overlapping submaps are never
/// fused voxel-wise: the raycast keeps the nearest hit.
///
/// # Example
///
/// ```
/// use kornia_3d::camera::PinholeCamera;
/// use kornia_3d::depth::DepthImage;
/// use kornia_3d::pose::Pose3d;
/// use kornia_3d::tsdf::*;
/// use kornia_image::ImageSize;
///
/// let size = ImageSize { width: 32, height: 24 };
/// let camera = PinholeCamera { fx: 30.0, fy: 30.0, cx: 15.5, cy: 11.5, ..PinholeCamera::IDENTITY };
/// let sensor = PinholeSensor::new(&camera, size, DepthRange::new(0.1, 5.0)?)?;
/// let rig = SensorRig::new(vec![RigSensor { id: SensorId(0), sensor, body_from_sensor: Pose3d::IDENTITY }])?;
/// let mut map = SubmapTsdf::new(SubmapParams {
///     layout: TsdfLayout::new(0.05, 4.0)?,
///     volume: TsdfParams { block_capacity: 256, ..Default::default() },
///     arena_blocks: 1024,
///     max_submaps: 4,
/// })?;
/// map.add_agent(AgentId(0), rig, SpawnPolicy::default())?;
/// let depth = DepthImage::from_size_val(size, 1000u16, 1000.0)?;
/// let frames = [SensorFrame { sensor: SensorId(0), depth: (&depth).into(), color: None }];
/// let step = AgentStep { agent: AgentId(0), stamp: 1, world_from_body: Pose3d::IDENTITY, frames: &frames };
/// let report = map.integrate(&mut TsdfWorkspace::new(TsdfKernel::Scalar), &step)?;
/// assert!(report.spawned && report.stats.updated_voxels > 0);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct SubmapTsdf {
    book: Book<BlockIndex>,
    arena: Pools,
}

impl SubmapTsdf {
    /// Creates an empty map and preallocates `max_submaps` submap slots
    /// (each with a hash for `volume.block_capacity` blocks) and the arena.
    ///
    /// # Arguments
    ///
    /// * `params` - Layout, voxel parameters and capacities.
    ///
    /// # Returns
    ///
    /// The map.
    ///
    /// # Errors
    ///
    /// [`TsdfError::InvalidParameter`] for a zero or oversized capacity, or
    /// an arena or submap slots the allocator cannot reserve.
    pub fn new(params: SubmapParams) -> Result<Self, TsdfError> {
        let book = Book::new(params)?;
        let p = &book.params;
        let arena = Pools::with_capacity(p.arena_blocks, p.volume.color).ok_or(
            TsdfError::InvalidParameter {
                field: "arena_blocks",
                value: p.arena_blocks as f64,
            },
        )?;
        Ok(Self { arena, book })
    }

    /// Map parameters.
    ///
    /// # Returns
    ///
    /// The parameters given to [`SubmapTsdf::new`].
    pub fn params(&self) -> &SubmapParams {
        &self.book.params
    }

    /// Registers an agent with its rig and spawn policy.
    ///
    /// # Arguments
    ///
    /// * `agent` - New agent id.
    /// * `rig` - Its sensors.
    /// * `spawn` - Its spawn policy.
    ///
    /// # Returns
    ///
    /// `Ok(())` once registered.
    ///
    /// # Errors
    ///
    /// [`TsdfError::DuplicateAgent`], [`TsdfError::InvalidParameter`]
    /// (policy).
    pub fn add_agent(
        &mut self,
        agent: AgentId,
        rig: SensorRig,
        spawn: SpawnPolicy,
    ) -> Result<(), TsdfError> {
        self.book.add_agent(agent, rig, spawn)
    }

    fn view(&self, slot: usize) -> VolumeRef<'_> {
        VolumeRef {
            index: &self.book.headers[slot].index,
            pools: &self.arena,
            grid: self.book.params.layout.grid(),
        }
    }

    /// Applies one validated step.
    fn apply_step(
        &mut self,
        ws: &mut TsdfWorkspace,
        step: &AgentStep<'_>,
    ) -> Result<StepReport, TsdfError> {
        let plan = self.book.plan(step)?;
        let mut order = std::mem::take(&mut ws.frame_order);
        Book::<BlockIndex>::order_frames(step, &mut order);
        let Book {
            headers,
            params,
            agents,
            ..
        } = &mut self.book;
        let rig = &agents[plan.agent].rig;
        let res = integrate_step(
            &mut headers[plan.slot].index,
            &mut self.arena,
            &params.layout.grid(),
            &params.volume,
            ws,
            step.frames.len(),
            |s| observation(rig, &plan, step, &order, s),
        );
        ws.frame_order = order;
        self.book.finish(&plan, step, res)
    }

    /// Integrates one agent step into the agent's active submap, spawning
    /// a new submap first when the agent's policy says so.
    ///
    /// The step's frames are applied in ascending sensor id; each sensor's
    /// pose in the submap is `world_from_submap⁻¹ ∘ world_from_body ∘
    /// body_from_sensor` (in `f64`).
    ///
    /// # Arguments
    ///
    /// * `ws` - Reused scratch.
    /// * `step` - The step.
    ///
    /// # Returns
    ///
    /// The submap used, whether it was spawned, and the counters.
    ///
    /// # Errors
    ///
    /// [`TsdfError::FpEnvironment`], [`TsdfError::UnknownAgent`],
    /// [`TsdfError::StaleStamp`], [`TsdfError::InvalidTransform`] (body
    /// pose, or a new submap pose without `f32` rows),
    /// [`TsdfError::UnknownSensor`], [`TsdfError::DuplicateSensor`],
    /// observation errors, [`TsdfError::PoolFull`],
    /// [`TsdfError::TooManySubmaps`]; on error the map is unchanged.
    pub fn integrate(
        &mut self,
        ws: &mut TsdfWorkspace,
        step: &AgentStep<'_>,
    ) -> Result<StepReport, TsdfError> {
        check_fp_env()?;
        ws.check_workers_fp_env()?;
        self.book.validate_step(step)?;
        self.apply_step(ws, step)
    }

    /// Integrates several agents' steps in `(stamp, agent)` order, so any
    /// permutation of the same batch gives the same submaps as a serial
    /// replay in that order. Call boundaries are not reordered: a later
    /// call's step with a stamp at or below its agent's last one fails with
    /// [`TsdfError::StaleStamp`], and when agents compete for shared
    /// capacity (submap slots, arena pages) splitting the steps into calls
    /// differently can change the result.
    ///
    /// # Arguments
    ///
    /// * `ws` - Reused scratch.
    /// * `steps` - Steps of any agents, any order.
    ///
    /// # Returns
    ///
    /// The number of steps and spawns, and the summed counters.
    ///
    /// # Errors
    ///
    /// [`TsdfError::FpEnvironment`] unwrapped, before any step is
    /// examined; otherwise [`TsdfError::Batch`] with the input index of the
    /// failing step. The whole batch is validated first (nothing applied on a validation
    /// error, including [`TsdfError::DuplicateStep`]); if a step fails
    /// while applying, the steps before it in `(stamp, agent)` order stay
    /// applied.
    pub fn integrate_batch(
        &mut self,
        ws: &mut TsdfWorkspace,
        steps: &[AgentStep<'_>],
    ) -> Result<BatchReport, TsdfError> {
        check_fp_env()?;
        ws.check_workers_fp_env()?;
        let mut order = std::mem::take(&mut ws.batch_order);
        let res = Book::batch(
            &mut (&mut *self, &mut *ws),
            |(m, _)| &mut m.book,
            &mut order,
            steps,
            |(m, ws), s| m.apply_step(ws, s),
        );
        ws.batch_order = order;
        res
    }

    /// Moves submaps (e.g. after a pose-graph optimisation); never
    /// re-integrates. All poses are validated before any is applied.
    ///
    /// # Arguments
    ///
    /// * `poses` - New world poses of some submaps.
    ///
    /// # Returns
    ///
    /// `Ok(())` once applied.
    ///
    /// # Errors
    ///
    /// [`TsdfError::UnknownSubmap`] or [`TsdfError::InvalidTransform`]
    /// (also for a pose without `f32` rows, which meshing needs); nothing
    /// is applied then.
    pub fn set_submap_poses(&mut self, poses: &[SubmapPose]) -> Result<(), TsdfError> {
        self.book.set_submap_poses(poses)
    }

    /// Submap ids.
    ///
    /// # Returns
    ///
    /// The ids of every submap, ascending.
    pub fn submap_ids(&self) -> impl Iterator<Item = SubmapId> + '_ {
        self.book.submap_ids()
    }

    /// The agent's active submap.
    ///
    /// # Arguments
    ///
    /// * `agent` - Agent id.
    ///
    /// # Returns
    ///
    /// Its active submap, `None` before its first step or if unknown.
    pub fn active_submap(&self, agent: AgentId) -> Option<SubmapId> {
        self.book.active_submap(agent)
    }

    /// A submap's world pose.
    ///
    /// # Arguments
    ///
    /// * `id` - Submap id.
    ///
    /// # Returns
    ///
    /// `world_from_submap`, `None` for an unknown id.
    pub fn submap_pose(&self, id: SubmapId) -> Option<Pose3d> {
        self.book
            .slot_of(id)
            .map(|s| self.book.headers[s].world_from_submap)
    }

    /// Test hook: the local pool order (key per pool index) of a submap.
    #[cfg(test)]
    pub(crate) fn pool_keys(&self, id: SubmapId) -> Option<&[u64]> {
        self.book
            .slot_of(id)
            .map(|s| self.book.headers[s].index.pool_keys.as_slice())
    }

    /// Test hook: a submap's block index (the CUDA parity tests).
    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn submap_index(&self, id: SubmapId) -> Option<&BlockIndex> {
        self.book.slot_of(id).map(|s| &self.book.headers[s].index)
    }

    /// Blocks of a submap.
    ///
    /// # Arguments
    ///
    /// * `id` - Submap id.
    ///
    /// # Returns
    ///
    /// Its allocated block count, `None` for an unknown id.
    pub fn submap_blocks(&self, id: SubmapId) -> Option<usize> {
        self.book
            .slot_of(id)
            .map(|s| self.book.headers[s].index.len())
    }

    /// Extracts the meshes of the selected submaps in the world frame,
    /// ascending submap id (each as [`super::TsdfVolume::extract_mesh_into`],
    /// mapped by its `world_from_submap`).
    ///
    /// # Arguments
    ///
    /// * `ws` - Reused scratch.
    /// * `filter` - Submaps to mesh.
    /// * `params` - Weight threshold, normals, colours.
    /// * `mesh` - Output mesh (cleared first).
    ///
    /// # Returns
    ///
    /// `Ok(())` once `mesh` holds the surface.
    ///
    /// # Errors
    ///
    /// [`TsdfError::UnknownAgent`], [`TsdfError::UnknownSubmap`],
    /// [`TsdfError::InvalidParameter`], [`TsdfError::MeshTooLarge`],
    /// [`TsdfError::InvalidTransform`], [`TsdfError::FpEnvironment`]; on
    /// error the content of `mesh` is unspecified.
    pub fn extract_mesh_into(
        &self,
        ws: &mut TsdfWorkspace,
        filter: SubmapFilter<'_>,
        params: &MeshParams,
        mesh: &mut TriangleMesh,
    ) -> Result<(), TsdfError> {
        check_fp_env()?;
        params.validate(self.arena.color)?;
        self.book.check_filter(&filter)?;
        mesh.clear();
        for &slot in &self.book.live {
            let h = &self.book.headers[slot as usize];
            if filter.matches(h.id) {
                let xf = rigid_from_pose(&h.world_from_submap)?;
                extract_view(&self.view(slot as usize), params, ws, mesh, Some(&xf))?;
            }
        }
        Ok(())
    }

    /// Re-meshes the changed blocks of every submap into `cache`.
    ///
    /// # Arguments
    ///
    /// * `ws` - Reused scratch.
    /// * `params` - Weight threshold, normals, colours.
    /// * `cache` - This map's cache.
    ///
    /// # Returns
    ///
    /// Summed counters over the submaps.
    ///
    /// # Errors
    ///
    /// [`TsdfError::InvalidParameter`], [`TsdfError::FpEnvironment`].
    pub fn update_mesh_cache(
        &self,
        ws: &mut TsdfWorkspace,
        params: &MeshParams,
        cache: &mut SubmapMeshCache,
    ) -> Result<MeshUpdateStats, TsdfError> {
        check_fp_env()?;
        params.validate(self.arena.color)?;
        let mut stats = MeshUpdateStats::default();
        for &slot in &self.book.live {
            let s = slot as usize;
            let c = cache.slot_cache(s);
            let st = update_cache(&self.view(s), ws, params, c);
            stats.accumulate(&st);
        }
        Ok(stats)
    }

    /// Checks a raycast and fills the workspace's per-submap constants.
    fn collect_rays(
        &self,
        ws: &mut TsdfWorkspace,
        camera: &PinholeCamera,
        size: ImageSize,
        world_from_camera: &Pose3d,
        filter: &SubmapFilter<'_>,
        params: &RaycastParams,
    ) -> Result<(), TsdfError> {
        let k = check_raycast(camera, size, params, self.arena.color)?;
        check_pose(world_from_camera)?;
        self.book.check_filter(filter)?;
        ws.ray_params.clear();
        ws.ray_slots.clear();
        // room for every slot: cold once, then raycasts after spawns reuse it
        ws.ray_params.reserve(self.book.headers.len());
        ws.ray_slots.reserve(self.book.headers.len());
        for &slot in &self.book.live {
            let h = &self.book.headers[slot as usize];
            if !filter.matches(h.id) {
                continue;
            }
            // both factors validated (submap poses when set), so as integration
            let submap_from_camera = h.world_from_submap.inverse().compose(world_from_camera);
            let rp =
                core_params_composed(&self.book.params.layout, &k, &submap_from_camera, params)?;
            ws.ray_params.push(rp);
            ws.ray_slots.push(slot);
        }
        Ok(())
    }

    /// Raycasts the views the workspace holds into `out`, rows in parallel
    /// inside a pool (see `raycast_into`).
    fn cast(&self, ws: &TsdfWorkspace, size: ImageSize, out: RayOut<'_>) -> Result<(), TsdfError> {
        let slots = &ws.ray_slots;
        raycast_views(size, &ws.ray_params, |i| self.view(slots[i] as usize), out)
    }

    /// Raycasts a pinhole view of the selected submaps: each submap is
    /// marched in its own frame, ascending id, and the smallest hit depth
    /// wins (the lower id on a tie). Outputs are in the camera frame.
    ///
    /// Inside a rayon pool of more than one thread (`pool.install`) the
    /// rows run in parallel, with the same bits; elsewhere serially. Each
    /// pool's workers are checked once, on its first call, so they must
    /// keep the default FP environment for the pool's lifetime (any
    /// `TsdfKernel`).
    ///
    /// # Arguments
    ///
    /// * `ws` - Reused scratch.
    /// * `camera` - Intrinsics of the view, without distortion; the maps
    ///   set its size.
    /// * `world_from_camera` - Camera pose in the world frame.
    /// * `filter` - Submaps to raycast.
    /// * `params` - March parameters.
    /// * `maps` - Output maps.
    ///
    /// # Returns
    ///
    /// `Ok(())` once the maps hold the view.
    ///
    /// # Errors
    ///
    /// As [`super::TsdfVolume::raycast_into`], plus
    /// [`TsdfError::UnknownAgent`] and [`TsdfError::UnknownSubmap`].
    pub fn raycast_into(
        &self,
        ws: &mut TsdfWorkspace,
        camera: &PinholeCamera,
        world_from_camera: &Pose3d,
        filter: SubmapFilter<'_>,
        params: &RaycastParams,
        maps: &mut RaycastMaps,
    ) -> Result<(), TsdfError> {
        let size = maps.size();
        self.collect_rays(ws, camera, size, world_from_camera, &filter, params)?;
        let out = maps_out(params, maps)?;
        self.cast(ws, size, out)
    }

    /// Raycasts every level of an RGB-D ICP pyramid (vertex and normal
    /// maps at each level's camera) from the selected submaps. The levels'
    /// depth sigmas are dropped.
    ///
    /// Inside a rayon pool of more than one thread (`pool.install`) the
    /// rows run in parallel, with the same bits; elsewhere serially. Each
    /// pool's workers are checked once, on its first call, so they must
    /// keep the default FP environment for the pool's lifetime (any
    /// `TsdfKernel`).
    ///
    /// # Arguments
    ///
    /// * `ws` - Reused scratch.
    /// * `world_from_camera` - Camera pose in the world frame.
    /// * `filter` - Submaps to raycast.
    /// * `params` - March parameters (`colors` is ignored).
    /// * `pyramid` - Pyramid to refill, e.g. from [`RgbdPyramid::zeroed`].
    ///
    /// # Returns
    ///
    /// `Ok(())` once every level holds the view.
    ///
    /// # Errors
    ///
    /// As [`SubmapTsdf::raycast_into`], plus [`TsdfError::Image`] for level
    /// maps not in host memory.
    pub fn raycast_pyramid_into(
        &self,
        ws: &mut TsdfWorkspace,
        world_from_camera: &Pose3d,
        filter: SubmapFilter<'_>,
        params: &RaycastParams,
        pyramid: &mut RgbdPyramid,
    ) -> Result<(), TsdfError> {
        let params = RaycastParams {
            colors: false,
            ..*params
        };
        for level in pyramid.levels.iter_mut() {
            let size = level.size();
            self.collect_rays(
                ws,
                level.camera(),
                size,
                world_from_camera,
                &filter,
                &params,
            )?;
            self.cast(ws, size, level_out(level)?)?;
        }
        Ok(())
    }

    /// Voxel and block-index memory held (agent and rig records are not
    /// counted).
    ///
    /// # Arguments
    ///
    /// * `agent` - One agent's submaps (their indices and voxel pages), or
    ///   `None` for the whole arena and every slot's block index.
    ///
    /// # Returns
    ///
    /// Bytes held and allocated blocks.
    pub fn memory_bytes(&self, agent: Option<AgentId>) -> MemoryReport {
        let mut blocks = 0;
        let mut bytes = 0;
        for &slot in &self.book.live {
            let h = &self.book.headers[slot as usize];
            if agent.is_none_or(|a| a == h.id.agent) {
                blocks += h.index.len();
                if agent.is_some() {
                    bytes += h.index.bytes() + self.arena.page_bytes(h.index.len());
                }
            }
        }
        if agent.is_none() {
            bytes = self.arena.bytes()
                + self
                    .book
                    .headers
                    .iter()
                    .map(|h| h.index.bytes())
                    .sum::<usize>();
        }
        MemoryReport { bytes, blocks }
    }

    /// FNV-1a 64 of one submap's blocks (as `TsdfVolume::content_hash`);
    /// `None` for an unknown id.
    #[cfg(test)]
    pub(crate) fn content_hash(&self, id: SubmapId) -> Option<u64> {
        self.book
            .slot_of(id)
            .map(|s| content_hash(&self.book.headers[s].index, &self.arena))
    }
}
