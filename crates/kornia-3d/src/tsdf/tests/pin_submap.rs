//! Pins of the multi-agent and submap rules: spawn criteria, fold order,
//! error atomicity, pool order per step, growth, registration and
//! validation.

use super::*;

const PI: f64 = std::f64::consts::PI;

fn at_x(x: f64) -> Pose3d {
    Pose3d::new(Mat3F64::IDENTITY, Vec3F64::new(x, 0.0, 0.0))
}

fn yaw(a: f64) -> Pose3d {
    Pose3d::new(mat(0.0, 0.0, a), Vec3F64::ZERO)
}

/// One 32 x 24 camera as sensor 0 of every agent.
fn cam_rig() -> SensorRig {
    SensorRig::new(vec![RigSensor {
        id: SensorId(0),
        sensor: pinhole(32, 24, 30.0, (0.1, 4.0)).sensor,
        body_from_sensor: Pose3d::IDENTITY,
    }])
    .unwrap()
}

/// A plane at 1 m over the whole image (about 35 blocks) ...
fn full_frame() -> DepthImage<f32> {
    DepthImage::from_size_val(
        ImageSize {
            width: 32,
            height: 24,
        },
        1.0f32,
        1.0,
    )
    .unwrap()
}

/// ... and a single valid pixel (at most 8 blocks).
fn one_pixel() -> DepthImage<f32> {
    let mut d = DepthImage::from_size_val(
        ImageSize {
            width: 32,
            height: 24,
        },
        0.0f32,
        1.0,
    )
    .unwrap();
    d.image_mut().as_slice_mut()[12 * 32 + 16] = 1.0;
    d
}

fn sparams(max_submaps: usize, growth: PoolGrowth, cap: usize) -> SubmapParams {
    SubmapParams {
        layout: TsdfLayout::new(VOXEL, 4.0).unwrap(),
        volume: TsdfParams {
            color: false,
            growth,
            ..params(cap)
        },
        arena_blocks: 4096,
        max_submaps,
    }
}

fn mini(params: SubmapParams, agents: &[(u32, SpawnPolicy)]) -> SubmapTsdf {
    let mut map = SubmapTsdf::new(params).unwrap();
    for &(a, spawn) in agents {
        map.add_agent(AgentId(a), cam_rig(), spawn).unwrap();
    }
    map
}

fn frame(sensor: u32, d: &DepthImage<f32>) -> SensorFrame<'_> {
    SensorFrame {
        sensor: SensorId(sensor),
        depth: d.into(),
        color: None,
    }
}

fn run(
    map: &mut SubmapTsdf,
    ws: &mut TsdfWorkspace,
    agent: u32,
    stamp: u64,
    body: Pose3d,
    d: &DepthImage<f32>,
) -> Result<StepReport, TsdfError> {
    let f = [frame(0, d)];
    map.integrate(
        ws,
        &AgentStep {
            agent: AgentId(agent),
            stamp,
            world_from_body: body,
            frames: &f,
        },
    )
}

fn id(agent: u32, seq: u32) -> SubmapId {
    SubmapId {
        agent: AgentId(agent),
        seq,
    }
}

// ---------------------------------------------------------------- spawn ----

fn spawn_flags(policy: SpawnPolicy, bodies: &[Pose3d]) -> Vec<bool> {
    let d = one_pixel();
    let mut map = mini(sparams(32, PoolGrowth::Geometric, 64), &[(0, policy)]);
    let mut ws = TsdfWorkspace::default();
    bodies
        .iter()
        .enumerate()
        .map(|(i, b)| {
            run(&mut map, &mut ws, 0, i as u64 + 1, *b, &d)
                .unwrap()
                .spawned
        })
        .collect()
}

#[test]
fn tsdf_submap_spawn_boundaries() -> R {
    let policy = SpawnPolicy::default();
    // the first step of an agent always spawns; nothing else does by default
    assert_eq!(
        spawn_flags(policy, &[at_x(0.0), at_x(50.0), yaw(3.0)]),
        [true, false, false]
    );
    // translation is measured from the spawn pose, not the previous step
    let t = SpawnPolicy {
        max_translation: 0.5,
        ..policy
    };
    assert_eq!(
        spawn_flags(t, &[at_x(0.0), at_x(0.3), at_x(0.6), at_x(0.9)]),
        [true, false, true, false]
    );
    // |t| >= max: exactly on the limit spawns, a hair below does not
    assert_eq!(spawn_flags(t, &[at_x(0.0), at_x(0.5)]), [true, true]);
    assert_eq!(
        spawn_flags(t, &[at_x(0.0), at_x(0.499_999_9)]),
        [true, false]
    );
    // a tiny limit is not squared to zero: no motion does not meet it
    let tiny = SpawnPolicy {
        max_translation: 1e-200,
        ..policy
    };
    assert_eq!(
        spawn_flags(tiny, &[at_x(0.0), at_x(0.0), at_x(0.0)]),
        [true, false, false]
    );
    // rotation: angle(R_s^T R) >= max
    let r = SpawnPolicy {
        max_rotation: 0.4,
        ..policy
    };
    assert_eq!(
        spawn_flags(r, &[yaw(0.0), yaw(0.3), yaw(0.5)]),
        [true, false, true]
    );
    let r0 = SpawnPolicy {
        max_rotation: 0.0,
        ..policy
    };
    assert_eq!(
        spawn_flags(r0, &[yaw(0.0), yaw(0.0), yaw(0.0)]),
        [true, true, true]
    );
    // a zero limit spawns even when a near-tolerance rotation puts cos > 1
    let scaled = Pose3d::new(Mat3F64::IDENTITY * (1.0 + 4.9e-6), Vec3F64::ZERO);
    assert_eq!(
        spawn_flags(r0, &[scaled, scaled, scaled]),
        [true, true, true]
    );
    let rpi = SpawnPolicy {
        max_rotation: PI,
        ..policy
    };
    assert_eq!(spawn_flags(rpi, &[yaw(0.0), yaw(3.0)]), [true, false]);
    // blocks: >= max_blocks of the active submap
    let b1 = SpawnPolicy {
        max_blocks: 1,
        ..policy
    };
    assert_eq!(spawn_flags(b1, &[at_x(0.0); 3]), [true, true, true]);
    let b_big = SpawnPolicy {
        max_blocks: 100,
        ..policy
    };
    assert_eq!(spawn_flags(b_big, &[at_x(0.0); 3]), [true, false, false]);
    // steps: a submap takes max_steps steps, then the next one spawns
    let s3 = SpawnPolicy {
        max_steps: 3,
        ..policy
    };
    assert_eq!(
        spawn_flags(s3, &[at_x(0.0); 7]),
        [true, false, false, true, false, false, true]
    );
    // the step that spawns goes to the new submap only: ids count up per agent
    let d = one_pixel();
    let mut map = mini(sparams(8, PoolGrowth::Fixed, 64), &[(2, s3), (5, s3)]);
    let mut ws = TsdfWorkspace::default();
    let mut seqs = Vec::new();
    for k in 0..4u64 {
        // the other agent's steps never count toward this agent's max_steps
        seqs.push(run(&mut map, &mut ws, 2, 2 * k + 1, at_x(0.0), &d)?.submap);
        run(&mut map, &mut ws, 5, 2 * k + 2, at_x(0.0), &d)?;
    }
    assert_eq!(seqs, [id(2, 0), id(2, 0), id(2, 0), id(2, 1)]);
    assert_eq!(map.active_submap(AgentId(2)), Some(id(2, 1)));
    assert_eq!(map.active_submap(AgentId(9)), None);
    Ok(())
}

#[test]
fn tsdf_submap_spawn_huge_travel() -> R {
    // travel whose square overflows: a finite limit spawns, but a submap
    // pose without f32 rows fails before any change; an infinite limit
    // never spawns (the step then fails at the f32 sensor pose)
    let d = one_pixel();
    let far = at_x(1e155);
    let t = SpawnPolicy {
        max_translation: 0.5,
        ..SpawnPolicy::default()
    };
    let mut map = mini(sparams(4, PoolGrowth::Fixed, 64), &[(0, t)]);
    let mut ws = TsdfWorkspace::default();
    run(&mut map, &mut ws, 0, 1, at_x(0.0), &d)?;
    let hm = snapshot(&map);
    let e = run(&mut map, &mut ws, 0, 2, far, &d).unwrap_err();
    assert!(matches!(e, TsdfError::InvalidTransform), "{e}");
    assert_eq!(snapshot(&map), hm);
    // stamp 2 is still free
    assert!(run(&mut map, &mut ws, 0, 2, at_x(1.0), &d)?.spawned);
    assert_eq!(map.submap_ids().collect::<Vec<_>>(), [id(0, 0), id(0, 1)]);
    let mut map = mini(
        sparams(4, PoolGrowth::Fixed, 64),
        &[(0, SpawnPolicy::default())],
    );
    run(&mut map, &mut ws, 0, 1, at_x(0.0), &d)?;
    let e = run(&mut map, &mut ws, 0, 2, far, &d).unwrap_err();
    assert!(matches!(e, TsdfError::InvalidTransform), "{e}");
    assert_eq!(map.submap_ids().collect::<Vec<_>>(), [id(0, 0)]);
    Ok(())
}

#[test]
fn tsdf_submap_spawn_ignores_submap_moves() -> R {
    // travel and rotation are measured in the submap frame: moving the active
    // submap and then following the corrected trajectory is no motion
    let d = one_pixel();
    let t = SpawnPolicy {
        max_translation: 0.5,
        ..SpawnPolicy::default()
    };
    let mut map = mini(sparams(4, PoolGrowth::Fixed, 64), &[(0, t)]);
    let mut ws = TsdfWorkspace::default();
    assert!(run(&mut map, &mut ws, 0, 1, at_x(0.0), &d)?.spawned);
    map.set_submap_poses(&[SubmapPose {
        id: id(0, 0),
        world_from_submap: at_x(1.0),
    }])?;
    assert!(!run(&mut map, &mut ws, 0, 2, at_x(1.3), &d)?.spawned);
    assert!(run(&mut map, &mut ws, 0, 3, at_x(1.6), &d)?.spawned);
    let r = SpawnPolicy {
        max_rotation: 0.2,
        frame: SubmapFrame::BodyAtSpawn,
        ..SpawnPolicy::default()
    };
    let mut map = mini(sparams(4, PoolGrowth::Fixed, 64), &[(0, r)]);
    assert!(run(&mut map, &mut ws, 0, 1, yaw(0.0), &d)?.spawned);
    map.set_submap_poses(&[SubmapPose {
        id: id(0, 0),
        world_from_submap: yaw(1.0),
    }])?;
    assert!(!run(&mut map, &mut ws, 0, 2, yaw(1.0), &d)?.spawned);
    assert!(run(&mut map, &mut ws, 0, 3, yaw(1.3), &d)?.spawned);
    Ok(())
}

#[test]
fn tsdf_submap_near_tolerance_poses_compose() -> R {
    // each factor passes the rotation check, their product does not; the
    // composed sensor pose is not re-checked, so a validated step applies
    let scaled = Pose3d::new(Mat3F64::IDENTITY * (1.0 + 4.9e-6), Vec3F64::ZERO);
    assert!(check_pose(&scaled).is_ok());
    assert!(check_pose(&scaled.inverse().compose(&scaled)).is_err());
    let d = one_pixel();
    let fr = [frame(0, &d)];
    let st = |agent: u32, stamp: u64| AgentStep {
        agent: AgentId(agent),
        stamp,
        world_from_body: scaled,
        frames: &fr,
    };
    let body = SpawnPolicy {
        frame: SubmapFrame::BodyAtSpawn,
        ..SpawnPolicy::default()
    };
    // agent 0: submap = body; agent 1: translation-only submap, scaled mount
    let mut map = mini(sparams(4, PoolGrowth::Fixed, 64), &[(0, body)]);
    let mounted = SensorRig::new(vec![RigSensor {
        id: SensorId(0),
        sensor: pinhole(32, 24, 30.0, (0.1, 4.0)).sensor,
        body_from_sensor: scaled,
    }])?;
    map.add_agent(AgentId(1), mounted, SpawnPolicy::default())?;
    let mut ws = TsdfWorkspace::default();
    assert!(map.integrate(&mut ws, &st(0, 1))?.spawned);
    let r = map.integrate_batch(&mut ws, &[st(1, 2), st(0, 2), st(1, 3)])?;
    assert_eq!((r.steps, r.spawned), (3, 1));
    assert!(r.stats.updated_voxels > 0);
    // a raycast from the same pose composes the same way
    let ps = pinhole(32, 24, 30.0, (0.1, 4.0)).sensor;
    let rp = RaycastParams::new(&map.params().layout, 0.1, 4.0)?;
    let agent0 = SubmapFilter::Agents(&[AgentId(0)]);
    let mut maps = RaycastMaps::new(ps.size(), false)?;
    map.raycast_into(&mut ws, ps.camera(), &scaled, agent0, &rp, &mut maps)?;
    let z = maps.depth().as_slice()[12 * 32 + 16];
    assert!((z - 1.0).abs() < VOXEL, "{z}");
    let mut pyr = RgbdPyramid::zeroed(ps.camera(), ps.size(), 2)?;
    map.raycast_pyramid_into(&mut ws, &scaled, agent0, &rp, &mut pyr)?;
    Ok(())
}

#[test]
fn tsdf_submap_near_tolerance_rotation_is_still() -> R {
    // a repeated near-tolerance pose is no rotation for a positive limit
    let scaled = Pose3d::new(Mat3F64::IDENTITY * (1.0 - 4.9e-6), Vec3F64::ZERO);
    assert!(check_pose(&scaled).is_ok());
    let d = one_pixel();
    for frame in [SubmapFrame::TranslationAtSpawn, SubmapFrame::BodyAtSpawn] {
        let r = SpawnPolicy {
            max_rotation: 0.001,
            frame,
            ..SpawnPolicy::default()
        };
        let mut map = mini(sparams(1, PoolGrowth::Fixed, 64), &[(0, r)]);
        let mut ws = TsdfWorkspace::default();
        assert!(run(&mut map, &mut ws, 0, 1, scaled, &d)?.spawned);
        assert!(!run(&mut map, &mut ws, 0, 2, scaled, &d)?.spawned);
        assert!(!run(&mut map, &mut ws, 0, 3, scaled, &d)?.spawned);
    }
    Ok(())
}

#[test]
fn tsdf_submap_frame_at_spawn() -> R {
    let d = one_pixel();
    let body = pose(0.0, 0.3, 0.0, [0.2, 0.0, 0.1]);
    let on_axis = BlockKey::new(0, 0, 6)?.bits();
    for (frame, in_submap_frame) in [
        (SubmapFrame::BodyAtSpawn, true),
        (SubmapFrame::TranslationAtSpawn, false),
    ] {
        let spawn = SpawnPolicy {
            frame,
            ..SpawnPolicy::default()
        };
        let mut map = mini(sparams(4, PoolGrowth::Fixed, 64), &[(0, spawn)]);
        let mut ws = TsdfWorkspace::default();
        let r = run(&mut map, &mut ws, 0, 1, body, &d)?;
        let p = map.submap_pose(r.submap).unwrap();
        if in_submap_frame {
            assert_eq!(p, body);
        } else {
            assert_eq!(p.rotation, Mat3F64::IDENTITY);
            assert_eq!(p.translation, body.translation);
        }
        // the pixel on the optical axis is 1 m ahead of the body in the
        // submap frame only when the submap frame is the body frame
        assert_eq!(
            map.pool_keys(r.submap).unwrap().contains(&on_axis),
            in_submap_frame
        );
        // later steps never move the submap
        run(&mut map, &mut ws, 0, 2, at_x(3.0), &d)?;
        assert_eq!(map.submap_pose(r.submap), Some(p));
    }
    Ok(())
}

// ---------------------------------------------------------- atomicity ----

#[test]
fn tsdf_submap_failed_step_changes_nothing() -> R {
    let (full, one) = (full_frame(), one_pixel());
    let mut map = mini(
        sparams(4, PoolGrowth::Fixed, 16),
        &[(0, SpawnPolicy::default())],
    );
    let mut ws = TsdfWorkspace::default();
    let e = run(&mut map, &mut ws, 0, 5, Pose3d::IDENTITY, &full).unwrap_err();
    assert!(matches!(e, TsdfError::PoolFull { capacity: 16, .. }), "{e}");
    assert_eq!(map.active_submap(AgentId(0)), None);
    assert_eq!(map.submap_ids().count(), 0);
    assert_eq!(map.memory_bytes(None).blocks, 0);
    // the stamp was not consumed and no submap number was burnt
    let r = run(&mut map, &mut ws, 0, 5, Pose3d::IDENTITY, &one)?;
    assert_eq!((r.submap, r.spawned), (id(0, 0), true));
    let before = snapshot(&map);
    // an unknown sensor, a mirror pose, a wrong depth size: all rejected whole
    let bad_sensor = [frame(9, &one)];
    let unknown = AgentStep {
        agent: AgentId(0),
        stamp: 6,
        world_from_body: Pose3d::IDENTITY,
        frames: &bad_sensor,
    };
    let e = map.integrate(&mut ws, &unknown).unwrap_err();
    assert!(matches!(e, TsdfError::UnknownSensor(SensorId(9))));
    let e = run(&mut map, &mut ws, 0, 6, mirror_pose(), &one).unwrap_err();
    assert!(matches!(e, TsdfError::InvalidTransform));
    let small = DepthImage::from_size_val(
        ImageSize {
            width: 8,
            height: 6,
        },
        1.0f32,
        1.0,
    )?;
    let e = run(&mut map, &mut ws, 0, 6, Pose3d::IDENTITY, &small).unwrap_err();
    assert!(matches!(e, TsdfError::SizeMismatch { .. }));
    assert_eq!(snapshot(&map), before);
    // stamp 6 is still free, and the step joins the active submap
    let r = run(&mut map, &mut ws, 0, 6, Pose3d::IDENTITY, &one)?;
    assert_eq!((r.submap, r.spawned), (id(0, 0), false));
    // a stale stamp is rejected (<=), and so is an unknown agent
    let e = run(&mut map, &mut ws, 0, 6, Pose3d::IDENTITY, &one).unwrap_err();
    assert!(matches!(
        e,
        TsdfError::StaleStamp {
            last: 6,
            got: 6,
            ..
        }
    ));
    let e = run(&mut map, &mut ws, 7, 1, Pose3d::IDENTITY, &one).unwrap_err();
    assert!(matches!(e, TsdfError::UnknownAgent(AgentId(7))));
    Ok(())
}

#[test]
fn tsdf_submap_failed_grown_spawn_changes_nothing() -> R {
    // agent 1's spawn grows a slot, then its mount fails the f32 sensor
    // pose: the slot is dropped again, so the total does not move
    let d = one_pixel();
    let mut map = mini(
        sparams(1, PoolGrowth::Geometric, 64),
        &[(0, SpawnPolicy::default())],
    );
    let far_mount = SensorRig::new(vec![RigSensor {
        id: SensorId(0),
        sensor: pinhole(32, 24, 30.0, (0.1, 4.0)).sensor,
        body_from_sensor: at_x(1e40),
    }])?;
    map.add_agent(AgentId(1), far_mount, SpawnPolicy::default())?;
    let mut ws = TsdfWorkspace::default();
    run(&mut map, &mut ws, 0, 1, Pose3d::IDENTITY, &d)?;
    let (mem, ids) = (map.memory_bytes(None), map.submap_ids().collect::<Vec<_>>());
    let e = run(&mut map, &mut ws, 1, 2, Pose3d::IDENTITY, &d).unwrap_err();
    assert!(matches!(e, TsdfError::InvalidTransform), "{e}");
    assert_eq!(map.memory_bytes(None), mem);
    assert_eq!(map.submap_ids().collect::<Vec<_>>(), ids);
    assert_eq!(map.active_submap(AgentId(1)), None);
    Ok(())
}

#[test]
fn tsdf_submap_registration_and_validation() -> R {
    let d = one_pixel();
    let mut map = mini(
        sparams(4, PoolGrowth::Geometric, 64),
        &[(0, SpawnPolicy::default())],
    );
    let e = map
        .add_agent(AgentId(0), cam_rig(), SpawnPolicy::default())
        .unwrap_err();
    assert!(matches!(e, TsdfError::DuplicateAgent(AgentId(0))));
    assert_eq!(map.params(), &sparams(4, PoolGrowth::Geometric, 64));
    // spawn policies: disabled criteria are the extremes, nonsense is rejected
    let base = SpawnPolicy::default();
    let bad = |p: SpawnPolicy, field: &str| {
        let mut m = SubmapTsdf::new(sparams(2, PoolGrowth::Fixed, 8)).unwrap();
        matches!(m.add_agent(AgentId(1), cam_rig(), p), Err(TsdfError::InvalidParameter { field: f, .. }) if f == field)
    };
    assert!(bad(
        SpawnPolicy {
            max_steps: 0,
            ..base
        },
        "max_steps"
    ));
    assert!(bad(
        SpawnPolicy {
            max_translation: f64::NAN,
            ..base
        },
        "max_translation"
    ));
    assert!(bad(
        SpawnPolicy {
            max_translation: -1.0,
            ..base
        },
        "max_translation"
    ));
    assert!(bad(
        SpawnPolicy {
            max_rotation: PI + 1e-9,
            ..base
        },
        "max_rotation"
    ));
    assert!(bad(
        SpawnPolicy {
            max_rotation: -0.1,
            ..base
        },
        "max_rotation"
    ));
    assert!(bad(
        SpawnPolicy {
            max_rotation: f64::NAN,
            ..base
        },
        "max_rotation"
    ));
    assert!(bad(
        SpawnPolicy {
            max_blocks: 0,
            ..base
        },
        "max_blocks"
    ));
    // arena and submap budgets
    let p = |f: &dyn Fn(&mut SubmapParams)| {
        let mut q = sparams(2, PoolGrowth::Fixed, 8);
        f(&mut q);
        SubmapTsdf::new(q).err()
    };
    let field = |e: Option<TsdfError>, name: &str| matches!(e, Some(TsdfError::InvalidParameter { field, .. }) if field == name);
    assert!(field(p(&|q| q.arena_blocks = 0), "arena_blocks"));
    assert!(field(p(&|q| q.max_submaps = 0), "max_submaps"));
    // filters name agents and submaps that exist
    let mut ws = TsdfWorkspace::default();
    run(&mut map, &mut ws, 0, 1, Pose3d::IDENTITY, &d)?;
    let mut mesh = TriangleMesh::new();
    let mp = MeshParams::default();
    let e = map
        .extract_mesh_into(&mut ws, SubmapFilter::Agents(&[AgentId(3)]), &mp, &mut mesh)
        .unwrap_err();
    assert!(matches!(e, TsdfError::UnknownAgent(AgentId(3))));
    let e = map
        .extract_mesh_into(&mut ws, SubmapFilter::Submaps(&[id(0, 4)]), &mp, &mut mesh)
        .unwrap_err();
    assert!(matches!(e, TsdfError::UnknownSubmap(s) if s == id(0, 4)));
    // mesh parameters: weight_threshold >= 1, colours need colour storage
    let e = map
        .extract_mesh_into(
            &mut ws,
            SubmapFilter::All,
            &MeshParams {
                weight_threshold: 0,
                ..mp
            },
            &mut mesh,
        )
        .unwrap_err();
    assert!(matches!(
        e,
        TsdfError::InvalidParameter {
            field: "weight_threshold",
            ..
        }
    ));
    let e = map
        .extract_mesh_into(
            &mut ws,
            SubmapFilter::All,
            &MeshParams { colors: true, ..mp },
            &mut mesh,
        )
        .unwrap_err();
    assert!(matches!(
        e,
        TsdfError::InvalidParameter {
            field: "colors",
            ..
        }
    ));
    // loop closure poses: one bad pose rejects the whole update
    let sid = id(0, 0);
    let before = map.submap_pose(sid).unwrap();
    let moved = pose(0.0, 0.0, 0.2, [1.0, 2.0, 3.0]);
    for (bad_id, bad_pose, want) in [
        (sid, mirror_pose(), "invalid"),
        // finite but without f32 rows: meshing could not place it
        (sid, at_x(1e300), "invalid"),
        (id(0, 9), Pose3d::IDENTITY, "unknown"),
    ] {
        let r = map.set_submap_poses(&[
            SubmapPose {
                id: sid,
                world_from_submap: moved,
            },
            SubmapPose {
                id: bad_id,
                world_from_submap: bad_pose,
            },
        ]);
        match want {
            "invalid" => assert!(matches!(r, Err(TsdfError::InvalidTransform))),
            _ => assert!(matches!(r, Err(TsdfError::UnknownSubmap(_)))),
        }
        assert_eq!(map.submap_pose(sid), Some(before), "{want}");
    }
    map.set_submap_poses(&[SubmapPose {
        id: sid,
        world_from_submap: moved,
    }])?;
    assert_eq!(map.submap_pose(sid), Some(moved));
    Ok(())
}

// --------------------------------------------------------- batch order ----

#[test]
fn tsdf_batch_order_is_stamp_then_agent() -> R {
    let d = one_pixel();
    let fr = [frame(0, &d)];
    let st = |agent: u32, stamp: u64| AgentStep {
        agent: AgentId(agent),
        stamp,
        world_from_body: Pose3d::IDENTITY,
        frames: &fr,
    };
    let two = || {
        mini(
            sparams(1, PoolGrowth::Fixed, 64),
            &[(0, SpawnPolicy::default()), (1, SpawnPolicy::default())],
        )
    };
    let mut ws = TsdfWorkspace::default();
    // only one submap fits: whichever step sorts first is applied, the other fails.
    // Input order is the opposite of the sorted order in both cases.
    // (stamp, agent): agent 1 at stamp 10 goes before agent 0 at stamp 20
    // (an (agent, stamp) order would apply agent 0)
    let mut m = two();
    let e = m
        .integrate_batch(&mut ws, &[st(0, 20), st(1, 10)])
        .unwrap_err();
    assert!(
        matches!(&e, TsdfError::Batch { index: 0, source } if matches!(**source, TsdfError::TooManySubmaps { max: 1 })),
        "{e}"
    );
    assert_eq!(m.submap_ids().collect::<Vec<_>>(), [id(1, 0)]);
    // a shared stamp is ordered by agent: agent 0 goes first
    let mut m = two();
    let e = m
        .integrate_batch(&mut ws, &[st(1, 10), st(0, 10)])
        .unwrap_err();
    assert!(matches!(&e, TsdfError::Batch { index: 0, .. }), "{e}");
    assert_eq!(m.submap_ids().collect::<Vec<_>>(), [id(0, 0)]);
    // a batch that validates applies every step and reports the sums
    let mut m = mini(
        sparams(4, PoolGrowth::Fixed, 64),
        &[(0, SpawnPolicy::default()), (1, SpawnPolicy::default())],
    );
    let r = m.integrate_batch(&mut ws, &[st(1, 3), st(0, 2), st(0, 4)])?;
    assert_eq!((r.steps, r.spawned), (3, 2));
    assert!(r.stats.updated_voxels > 0 && r.stats.new_blocks > 0);
    // static validation rejects the whole batch before anything is applied
    let before = snapshot(&m);
    let mirrored = AgentStep {
        world_from_body: mirror_pose(),
        ..st(0, 9)
    };
    let e = m
        .integrate_batch(&mut ws, &[st(1, 8), mirrored])
        .unwrap_err();
    assert!(
        matches!(&e, TsdfError::Batch { index: 1, source } if matches!(**source, TsdfError::InvalidTransform))
    );
    let e = m
        .integrate_batch(&mut ws, &[st(1, 8), st(0, 4)])
        .unwrap_err();
    assert!(
        matches!(&e, TsdfError::Batch { index: 1, source } if matches!(**source, TsdfError::StaleStamp { last: 4, got: 4, .. }))
    );
    let e = m
        .integrate_batch(&mut ws, &[st(1, 8), st(5, 9)])
        .unwrap_err();
    assert!(
        matches!(&e, TsdfError::Batch { index: 1, source } if matches!(**source, TsdfError::UnknownAgent(AgentId(5))))
    );
    assert_eq!(snapshot(&m), before);
    Ok(())
}

#[test]
fn tsdf_batch_does_not_union_steps() -> R {
    // allocation is per step: a batch of two steps allocates like two calls,
    // so the second step's new blocks follow the first's even where their keys
    // sort lower
    let d = full_frame();
    let fr = [frame(0, &d)];
    let (p0, p1) = (at_x(0.0), at_x(-0.6));
    let st = |stamp: u64, body: Pose3d| AgentStep {
        agent: AgentId(0),
        stamp,
        world_from_body: body,
        frames: &fr,
    };
    let fresh = || {
        mini(
            sparams(4, PoolGrowth::Geometric, 256),
            &[(0, SpawnPolicy::default())],
        )
    };
    let mut ws = TsdfWorkspace::default();
    let mut batch = fresh();
    batch.integrate_batch(&mut ws, &[st(2, p1), st(1, p0)])?;
    let mut calls = fresh();
    calls.integrate(&mut ws, &st(1, p0))?;
    let n0 = calls.pool_keys(id(0, 0)).unwrap().len();
    calls.integrate(&mut ws, &st(2, p1))?;
    let (kb, kc) = (
        batch.pool_keys(id(0, 0)).unwrap(),
        calls.pool_keys(id(0, 0)).unwrap(),
    );
    assert_eq!(kb, kc, "pool order");
    assert_eq!(snapshot(&batch), snapshot(&calls));
    // each step's new keys ascend, and the second step's start below the first step's last
    let (first, second) = (&kc[..n0], &kc[n0..]);
    assert!(first.windows(2).all(|w| w[0] < w[1]) && second.windows(2).all(|w| w[0] < w[1]));
    assert!(
        second.len() > 4 && second[0] < first[first.len() - 1],
        "the steps must interleave in key order"
    );
    Ok(())
}

// -------------------------------------------------------- growth policies ----

#[test]
fn tsdf_submap_growth_policies() -> R {
    let (full, one) = (full_frame(), one_pixel());
    let mut ws = TsdfWorkspace::default();
    // Fixed: a full arena fails the step and leaves the map untouched
    let mut p = sparams(4, PoolGrowth::Fixed, 4096);
    p.arena_blocks = 8;
    let mut map = mini(p, &[(0, SpawnPolicy::default())]);
    let e = run(&mut map, &mut ws, 0, 1, Pose3d::IDENTITY, &full).unwrap_err();
    assert!(matches!(e, TsdfError::PoolFull { capacity: 8, .. }), "{e}");
    assert_eq!(
        (map.submap_ids().count(), map.active_submap(AgentId(0))),
        (0, None)
    );
    // Geometric: the arena, the per-submap index and the header list all grow
    let spawn = SpawnPolicy {
        max_steps: 1,
        ..SpawnPolicy::default()
    };
    let mut p = sparams(1, PoolGrowth::Geometric, 4);
    p.arena_blocks = 8;
    let mut big = mini(sparams(8, PoolGrowth::Fixed, 4096), &[(0, spawn)]);
    let mut grown = mini(p, &[(0, spawn)]);
    for stamp in 1..=3 {
        let b = at_x(0.1 * stamp as f64);
        for m in [&mut big, &mut grown] {
            run(
                m,
                &mut ws,
                0,
                stamp,
                b,
                if stamp == 2 { &full } else { &one },
            )?;
        }
    }
    assert_eq!(grown.submap_ids().count(), 3);
    assert_eq!(
        snapshot(&grown),
        snapshot(&big),
        "growth never changes the stored bits"
    );
    assert!(grown.memory_bytes(None).blocks > 8);
    Ok(())
}

// ------------------------------------------------- multi-agent scenes ----

#[test]
fn tsdf_multi_agent_interleave_bitwise() -> R {
    let w = world();
    let data = steps(&w);
    // the replays below get agent 0's frames as 3, 1; the reference as 1, 3
    let frames: Vec<Vec<SensorFrame<'_>>> = data.iter().map(frames).collect();
    assert_eq!(frames[0][0].sensor, SensorId(3));
    let sorted: Vec<Vec<SensorFrame<'_>>> = frames
        .iter()
        .map(|f| {
            let mut f = f.clone();
            f.sort_by_key(|f| f.sensor);
            f
        })
        .collect();
    let step = |i: usize| agent_step(&data[i], &frames[i]);
    let mut ws = TsdfWorkspace::default();
    // serial reference in (stamp, agent, sensor) order
    let mut order: Vec<usize> = (0..data.len()).collect();
    order.sort_by_key(|&i| (data[i].stamp, data[i].agent));
    let mut serial = new_map(&w);
    let mut spawned = 0;
    for &i in &order {
        let s = agent_step(&data[i], &sorted[i]);
        spawned += serial.integrate(&mut ws, &s)?.spawned as usize;
    }
    assert_eq!(spawned, 6, "max_steps 2: 3 submaps per agent");
    // shuffled arrival in three batches, each agent's steps in order
    let batches: [&[usize]; 3] = [&[6, 1, 0, 5], &[8, 3, 2, 7], &[9, 4]];
    let mut shuffled = new_map(&w);
    let mut ws2 = TsdfWorkspace::default();
    let mut n = 0;
    for b in batches {
        let s: Vec<AgentStep<'_>> = b.iter().map(|&i| step(i)).collect();
        n += shuffled.integrate_batch(&mut ws2, &s)?.steps;
    }
    assert_eq!(n, 10);
    // agent 1 runs ahead of agent 0 (legal: stamps only increase per
    // agent), so the global order, arena pages and slots all differ
    let mut ahead = new_map(&w);
    for i in (5..10).chain(0..5) {
        ahead.integrate(&mut ws2, &step(i))?;
    }
    let (a, b) = (snapshot(&serial), snapshot(&shuffled));
    assert_eq!(a.len(), 6);
    assert_eq!(a, b);
    assert_eq!(a, snapshot(&ahead));
    let mut mesh_a = TriangleMesh::new();
    let mut mesh_b = TriangleMesh::new();
    let mp = MeshParams::default();
    serial.extract_mesh_into(&mut ws, SubmapFilter::All, &mp, &mut mesh_a)?;
    shuffled.extract_mesh_into(&mut ws, SubmapFilter::All, &mp, &mut mesh_b)?;
    assert!(!mesh_a.triangles.is_empty());
    assert_eq!(mesh_bits(&mesh_a), mesh_bits(&mesh_b));
    ahead.extract_mesh_into(&mut ws, SubmapFilter::All, &mp, &mut mesh_b)?;
    assert_eq!(mesh_bits(&mesh_a), mesh_bits(&mesh_b));
    Ok(())
}

#[test]
fn tsdf_submap_pose_update_moves_only_target_agent() -> R {
    let w = world();
    let data = steps(&w);
    let frames: Vec<Vec<SensorFrame<'_>>> = data.iter().map(frames).collect();
    let all: Vec<AgentStep<'_>> = (0..data.len())
        .map(|i| agent_step(&data[i], &frames[i]))
        .collect();
    let mut map = new_map(&w);
    let mut ws = TsdfWorkspace::default();
    map.integrate_batch(&mut ws, &all)?;
    let mp = MeshParams::default();
    let mut cache = SubmapMeshCache::new();
    map.update_mesh_cache(&mut ws, &mp, &mut cache)?;
    let mesh = |map: &SubmapTsdf, ws: &mut TsdfWorkspace, a: u32| {
        let mut m = TriangleMesh::new();
        map.extract_mesh_into(ws, SubmapFilter::Agents(&[AgentId(a)]), &mp, &mut m)
            .unwrap();
        m
    };
    let (a0, b0) = (mesh(&map, &mut ws, 0), mesh(&map, &mut ws, 1));
    assert!(!a0.triangles.is_empty() && !b0.triangles.is_empty());
    let hashes: Vec<_> = snapshot(&map).iter().map(|s| s.1).collect();
    // move agent 1's submaps by +1 m in x
    let moved: Vec<SubmapPose> = map
        .submap_ids()
        .filter(|id| id.agent == AgentId(1))
        .map(|id| {
            let mut p = map.submap_pose(id).unwrap();
            p.translation.x += 1.0;
            SubmapPose {
                id,
                world_from_submap: p,
            }
        })
        .collect();
    assert_eq!(moved.len(), 3);
    // an unknown id rejects the whole update
    let mut bad = moved.clone();
    bad.push(SubmapPose {
        id: SubmapId {
            agent: AgentId(1),
            seq: 99,
        },
        world_from_submap: Pose3d::IDENTITY,
    });
    assert!(matches!(
        map.set_submap_poses(&bad),
        Err(TsdfError::UnknownSubmap(_))
    ));
    assert_eq!(mesh_bits(&mesh(&map, &mut ws, 1)), mesh_bits(&b0));
    map.set_submap_poses(&moved)?;
    let (a1, b1) = (mesh(&map, &mut ws, 0), mesh(&map, &mut ws, 1));
    assert_eq!(mesh_bits(&a0), mesh_bits(&a1));
    assert_eq!(b0.vertices.len(), b1.vertices.len());
    assert!(b0.vertices.iter().zip(&b1.vertices).all(|(p, q)| {
        (q[0] - p[0] - 1.0).abs() < 1e-5 && (q[1] - p[1]).abs() < 1e-5 && (q[2] - p[2]).abs() < 1e-5
    }));
    // poses never touch the voxels
    let after: Vec<_> = snapshot(&map).iter().map(|s| s.1).collect();
    assert_eq!(hashes, after);
    // the cached meshes follow the new poses without re-meshing
    let st = map.update_mesh_cache(&mut ws, &mp, &mut cache)?;
    assert_eq!(st.remeshed_blocks, 0);
    let mut cached = TriangleMesh::new();
    cache.write_into(&map, SubmapFilter::Agents(&[AgentId(1)]), &mut cached)?;
    assert_eq!(mesh_bits(&cached), mesh_bits(&b1));
    Ok(())
}

#[test]
fn tsdf_submap_cache_with_capacity_matches_new() -> R {
    let w = world();
    let data = steps(&w);
    let frames: Vec<Vec<SensorFrame<'_>>> = data.iter().map(frames).collect();
    let all: Vec<AgentStep<'_>> = (0..data.len())
        .map(|i| agent_step(&data[i], &frames[i]))
        .collect();
    let mut map = new_map(&w);
    let mut ws = TsdfWorkspace::default();
    map.integrate_batch(&mut ws, &all)?;
    let mp = MeshParams::default();
    let mut plain = SubmapMeshCache::new();
    let mut reserved = SubmapMeshCache::with_capacity(16, 1 << 12, 1 << 12, 64);
    let (mut a, mut b) = (TriangleMesh::new(), TriangleMesh::new());
    for cache in [&mut plain, &mut reserved] {
        let st = map.update_mesh_cache(&mut ws, &mp, cache)?;
        assert!(st.remeshed_blocks > 0);
    }
    plain.write_into(&map, SubmapFilter::All, &mut a)?;
    reserved.write_into(&map, SubmapFilter::All, &mut b)?;
    assert!(!a.triangles.is_empty());
    assert_eq!(mesh_bits(&a), mesh_bits(&b));
    // a second update finds nothing to re-mesh
    let st = map.update_mesh_cache(&mut ws, &mp, &mut reserved)?;
    assert_eq!(st.remeshed_blocks, 0);
    Ok(())
}

#[test]
fn tsdf_raycast_multi_submap_nearest() -> R {
    let cam = pinhole(48, 36, 45.0, (0.1, 4.0));
    let size = cam.sensor.size();
    let mut map = SubmapTsdf::new(submap_params(false))?;
    let one = vec![(
        SensorId(0),
        pinhole(48, 36, 45.0, (0.1, 4.0)),
        Pose3d::IDENTITY,
    )];
    map.add_agent(AgentId(0), rig(&one), SpawnPolicy::default())?;
    map.add_agent(AgentId(1), rig(&one), SpawnPolicy::default())?;
    // 1.2: a fixed block skip from an unallocated sample would land behind
    // the plane; the exit jump stops at the first step inside its block
    let far = DepthImage::from_size_val(size, 1.2f32, 1.0)?;
    let near = DepthImage::from_size_val(size, 1.0f32, 1.0)?;
    let mut ws = TsdfWorkspace::default();
    for (agent, d) in [(AgentId(0), &far), (AgentId(1), &near)] {
        let f = [SensorFrame {
            sensor: SensorId(0),
            depth: d.into(),
            color: None,
        }];
        let step = AgentStep {
            agent,
            stamp: 1,
            world_from_body: Pose3d::IDENTITY,
            frames: &f,
        };
        map.integrate(&mut ws, &step)?;
    }
    let ps = &cam.sensor;
    let rp = RaycastParams::new(&submap_params(false).layout, 0.1, 4.0)?;
    let centre = (size.height / 2) * size.width + size.width / 2;
    let mut cast = |filter: SubmapFilter<'_>| -> Result<f32, TsdfError> {
        let mut maps = RaycastMaps::new(size, false)?;
        map.raycast_into(
            &mut ws,
            ps.camera(),
            &Pose3d::IDENTITY,
            filter,
            &rp,
            &mut maps,
        )?;
        Ok(maps.depth().as_slice()[centre])
    };
    let all = cast(SubmapFilter::All)?;
    let a0 = cast(SubmapFilter::Agents(&[AgentId(0)]))?;
    assert!((all - 1.0).abs() < VOXEL, "nearest submap wins: {all}");
    assert!((a0 - 1.2).abs() < VOXEL, "filtered to agent 0: {a0}");
    let unknown = SubmapId {
        agent: AgentId(0),
        seq: 7,
    };
    assert!(matches!(
        cast(SubmapFilter::Submaps(&[unknown])),
        Err(TsdfError::UnknownSubmap(_))
    ));
    Ok(())
}

#[test]
fn tsdf_submap_isolation_and_spawn() -> R {
    let w = world();
    let data = steps(&w);
    let frames: Vec<Vec<SensorFrame<'_>>> = data.iter().map(frames).collect();
    let mut map = new_map(&w);
    let mut ws = TsdfWorkspace::default();
    // only agent 0 integrates
    for i in 0..5 {
        let r = map.integrate(&mut ws, &agent_step(&data[i], &frames[i]))?;
        assert_eq!(r.spawned, i % 2 == 0);
        assert_eq!(r.submap.seq as usize, i / 2);
        assert_eq!(r.submap.agent, AgentId(0));
    }
    assert_eq!(map.active_submap(AgentId(1)), None);
    let (m0, m1) = (
        map.memory_bytes(Some(AgentId(0))),
        map.memory_bytes(Some(AgentId(1))),
    );
    assert_eq!((m1.blocks, m1.bytes), (0, 0));
    assert!(m0.blocks > 0 && m0.bytes > 0);
    // the agent's report sums its submaps; the whole map holds at least that
    let blocks: usize = map
        .submap_ids()
        .map(|id| map.submap_blocks(id).unwrap_or(0))
        .sum();
    assert_eq!(blocks, m0.blocks);
    let all = map.memory_bytes(None);
    assert!(all.blocks == m0.blocks && all.bytes >= m0.bytes);
    // TranslationAtSpawn: identity rotation at the spawning body position
    let id = SubmapId {
        agent: AgentId(0),
        seq: 1,
    };
    let p = map.submap_pose(id).unwrap();
    assert_eq!(p.rotation, Mat3F64::IDENTITY);
    assert_eq!(p.translation, data[2].body.translation);
    Ok(())
}

#[test]
fn tsdf_stale_and_duplicate_steps_rejected() -> R {
    let w = world();
    let data = steps(&w);
    let frames: Vec<Vec<SensorFrame<'_>>> = data.iter().map(frames).collect();
    let step = |i: usize, stamp: u64| AgentStep {
        stamp,
        ..agent_step(&data[i], &frames[i])
    };
    let mut map = new_map(&w);
    let mut ws = TsdfWorkspace::default();
    map.integrate(&mut ws, &step(0, 10))?;
    let before = snapshot(&map);
    assert!(matches!(
        map.integrate(&mut ws, &step(1, 10)),
        Err(TsdfError::StaleStamp {
            last: 10,
            got: 10,
            ..
        })
    ));
    let r = map.integrate_batch(&mut ws, &[step(1, 30), step(2, 30)]);
    assert!(
        matches!(r, Err(TsdfError::Batch { source, .. }) if matches!(*source, TsdfError::DuplicateStep { stamp: 30, .. }))
    );
    assert_eq!(snapshot(&map), before, "a rejected batch applies nothing");
    // unknown sensor and duplicated sensor
    let d = &data[0].depth[0].1;
    let f = [SensorFrame {
        sensor: SensorId(9),
        depth: d.into(),
        color: None,
    }];
    let r = map.integrate(
        &mut ws,
        &AgentStep {
            frames: &f,
            ..step(0, 99)
        },
    );
    assert!(matches!(r, Err(TsdfError::UnknownSensor(SensorId(9)))));
    let f = [frames[0][0], frames[0][0]];
    let r = map.integrate(
        &mut ws,
        &AgentStep {
            frames: &f,
            ..step(0, 99)
        },
    );
    assert!(matches!(r, Err(TsdfError::DuplicateSensor(_))));
    assert_eq!(snapshot(&map), before);
    Ok(())
}

#[test]
fn tsdf_batch_prefix_applied() -> R {
    let w = world();
    let data = steps(&w);
    let frames: Vec<Vec<SensorFrame<'_>>> = data.iter().map(frames).collect();
    let mut p = submap_params(false);
    p.max_submaps = 1;
    p.volume.growth = PoolGrowth::Fixed;
    let mut map = SubmapTsdf::new(p)?;
    let spawn = SpawnPolicy {
        max_steps: 1,
        ..SpawnPolicy::default()
    };
    map.add_agent(AgentId(0), rig(&w.rig_a), spawn)?;
    let s0 = agent_step(&data[0], &frames[0]);
    let s1 = agent_step(&data[1], &frames[1]);
    // input order reversed: the later step (by stamp) fails, the earlier stays
    let r = map.integrate_batch(&mut TsdfWorkspace::default(), &[s1, s0]);
    assert!(
        matches!(r, Err(TsdfError::Batch { index: 0, source }) if matches!(*source, TsdfError::TooManySubmaps { max: 1 }))
    );
    assert_eq!(map.submap_ids().count(), 1);
    Ok(())
}

// ---------------------------------------------------- FP environment ----

#[cfg(target_arch = "aarch64")]
#[test]
fn tsdf_submap_fp_environment_rejected_by_every_entry() {
    // flush-to-zero and a non-nearest rounding mode are both rejected, by
    // every submap call, before anything is written
    for bits in [1u64 << 24, 1 << 22] {
        std::thread::spawn(move || {
            let one = one_pixel();
            let cam = pinhole(32, 24, 30.0, (0.1, 4.0));
            let ps = &cam.sensor;
            let mut ws = TsdfWorkspace::default();
            let mut map = mini(
                sparams(4, PoolGrowth::Geometric, 64),
                &[(0, SpawnPolicy::default())],
            );
            run(&mut map, &mut ws, 0, 1, Pose3d::IDENTITY, &one).unwrap();
            let hm = snapshot(&map);
            let rp = RaycastParams::new(&map.params().layout, 0.1, 4.0).unwrap();
            let mp = MeshParams::default();
            let sz = ps.size();
            let (mut maps, mut mesh) = (RaycastMaps::new(sz, false).unwrap(), TriangleMesh::new());
            let mut pyr = RgbdPyramid::zeroed(ps.camera(), sz, 2).unwrap();
            let mut scache = SubmapMeshCache::new();
            let f = [frame(0, &one)];
            let st = AgentStep {
                agent: AgentId(0),
                stamp: 2,
                world_from_body: Pose3d::IDENTITY,
                frames: &f,
            };
            let w = Pose3d::IDENTITY;
            let all = SubmapFilter::All;
            with_fp_env(bits, || {
                let fp = |r: Result<(), TsdfError>| matches!(r, Err(TsdfError::FpEnvironment));
                assert!(fp(map.integrate(&mut ws, &st).map(|_| ())));
                assert!(fp(map.integrate_batch(&mut ws, &[st]).map(|_| ())));
                assert!(fp(map.extract_mesh_into(&mut ws, all, &mp, &mut mesh)));
                assert!(fp(map
                    .update_mesh_cache(&mut ws, &mp, &mut scache)
                    .map(|_| ())));
                assert!(fp(scache.write_into(&map, all, &mut mesh)));
                assert!(fp(map.raycast_into(
                    &mut ws,
                    ps.camera(),
                    &w,
                    all,
                    &rp,
                    &mut maps
                )));
                assert!(fp(map.raycast_pyramid_into(&mut ws, &w, all, &rp, &mut pyr)));
            });
            assert_eq!(snapshot(&map), hm);
            // the same calls work in the default environment
            map.raycast_into(&mut ws, ps.camera(), &w, all, &rp, &mut maps)
                .unwrap();
            map.integrate(&mut ws, &st).unwrap();
        })
        .join()
        .unwrap();
    }
}

// two overlapping submaps (nearest hit wins): the row-parallel raycast
// inside a pool matches the serial one bit for bit
#[test]
fn tsdf_submap_raycast_par_matches_serial() -> R {
    let mut map = mini(
        sparams(4, PoolGrowth::Geometric, 256),
        &[(0, SpawnPolicy::default()), (1, SpawnPolicy::default())],
    );
    let mut ws = TsdfWorkspace::default();
    let d = full_frame();
    run(&mut map, &mut ws, 0, 1, at_x(0.0), &d)?;
    run(&mut map, &mut ws, 1, 1, at_x(0.05).compose(&yaw(0.1)), &d)?;
    assert_eq!(map.submap_ids().count(), 2);
    let ps = pinhole(32, 24, 30.0, (0.1, 4.0)).sensor;
    let rp = RaycastParams::new(&map.params().layout, 0.1, 4.0)?;
    let view = at_x(0.02);
    let mut serial = RaycastMaps::new(ps.size(), false)?;
    map.raycast_into(
        &mut ws,
        ps.camera(),
        &view,
        SubmapFilter::All,
        &rp,
        &mut serial,
    )?;
    let mut par = RaycastMaps::new(ps.size(), false)?;
    shared_pool().install(|| {
        map.raycast_into(
            &mut ws,
            ps.camera(),
            &view,
            SubmapFilter::All,
            &rp,
            &mut par,
        )
    })?;
    let bits = |s: &[f32]| s.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert!(serial.depth().as_slice().iter().any(|&z| z > 0.0));
    assert_eq!(
        bits(serial.depth().as_slice()),
        bits(par.depth().as_slice())
    );
    assert_eq!(
        bits(serial.vertices().as_slice()),
        bits(par.vertices().as_slice())
    );
    assert_eq!(
        bits(serial.normals().as_slice()),
        bits(par.normals().as_slice())
    );
    Ok(())
}
