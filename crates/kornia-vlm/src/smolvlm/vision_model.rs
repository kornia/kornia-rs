use candle_core::{DType, Result, Tensor};
use candle_nn::{Conv2d, Conv2dConfig, Embedding, LayerNorm, Linear, Module};
use std::collections::HashMap;

use crate::context::InferenceContext;

const NUM_OF_HEADS: usize = 16;
const HEAD_DIM: usize = 72;

/// The dtype the attention scores are computed in for a given weight dtype.
/// The attention mask must be built in this same dtype (see `build_attention_mask`).
fn attention_compute_dtype(weight_dtype: DType) -> DType {
    // BF16: sufficient dynamic range, keep in BF16 directly.
    // FP16: pre-Ampere matmul accumulation is unsafe in FP16, upcast to F32.
    // F32: no-op either way.
    match weight_dtype {
        DType::BF16 => DType::BF16,
        _ => DType::F32,
    }
}

/// Builds the additive attention mask (0 for valid patches, -inf for padded ones)
/// in `dtype`, which must match the dtype of the attention scores it is added to.
///
/// patch_attention_masks: B x NumPatches (U32, 1 = valid, 0 = padded)
/// returns: B x 1 x NumPatches x NumPatches (`dtype`)
fn build_attention_mask(patch_attention_masks: &Tensor, dtype: DType) -> Result<Tensor> {
    let device = patch_attention_masks.device();
    let (batch, num_patches) = patch_attention_masks.dims2()?;

    // batch, 1 (broadcast over heads), query, key
    let expanded_masks = patch_attention_masks.unsqueeze(1)?.unsqueeze(1)?.expand(&[
        batch,
        1,
        num_patches,
        num_patches,
    ])?;

    let inverted_mask = Tensor::ones_like(&expanded_masks)?.sub(&expanded_masks)?;
    // -inf is representable in F32 and BF16 (the only dtypes this is built in)
    let neg_infs =
        Tensor::full(f32::NEG_INFINITY, inverted_mask.shape(), device)?.to_dtype(dtype)?;
    let zeros = Tensor::zeros(inverted_mask.shape(), dtype, device)?;
    inverted_mask.where_cond(&neg_infs, &zeros)
}

fn pixel_attention_mask_to_patch_attention_mask(pixel_attention_masks: &Tensor) -> Result<Tensor> {
    let (batch, patch_h, patch_w) = pixel_attention_masks.dims3()?;

    // The 384x384 input produces 27x27 patches from the first 378x378 pixels.
    let truncated = pixel_attention_masks
        .narrow(1, 0, patch_h - 3 * 2)?
        .narrow(2, 0, patch_w - 3 * 2)?;

    truncated
        .unsqueeze(2)?
        .unsqueeze(4)?
        .reshape(&[
            batch,
            patch_h / SmolVision::SUB_PATCH_SIZE,
            SmolVision::SUB_PATCH_SIZE,
            patch_w / SmolVision::SUB_PATCH_SIZE,
            SmolVision::SUB_PATCH_SIZE,
        ])?
        .permute([0, 1, 3, 2, 4])?
        .sum_keepdim([3, 4])?
        .squeeze(4)?
        .squeeze(3)?
        .gt(0.0)?
        .reshape(&[batch, 27 * 27])?
        .contiguous()?
        .to_dtype(DType::U32)
}

struct Attention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
}

impl Attention {
    fn new(q: Linear, k: Linear, v: Linear, o: Linear) -> Result<Self> {
        Ok(Self {
            q_proj: q,
            k_proj: k,
            v_proj: v,
            o_proj: o,
        })
    }

    fn forward(&self, x: &Tensor, attention_mask: &Tensor) -> Result<Tensor> {
        let (batches, patches, hidden_size) = x.dims3()?;
        let q = self.q_proj.forward(x)?;
        let k = self.k_proj.forward(x)?;
        let v = self.v_proj.forward(x)?;

        let q = q
            .reshape((batches, patches, NUM_OF_HEADS, HEAD_DIM))?
            .transpose(1, 2)?
            .contiguous()?;
        let k = k
            .reshape((batches, patches, NUM_OF_HEADS, HEAD_DIM))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = v
            .reshape((batches, patches, NUM_OF_HEADS, HEAD_DIM))?
            .transpose(1, 2)?
            .contiguous()?;

        let y = {
            let in_dtype = q.dtype();
            let weight_dtype = self.q_proj.weight().dtype();

            // see `attention_compute_dtype` for the BF16 / FP16 / F32 reasoning
            let compute_dtype = attention_compute_dtype(weight_dtype);

            let q = if q.dtype() != compute_dtype {
                q.to_dtype(compute_dtype)?
            } else {
                q
            };
            let k = if k.dtype() != compute_dtype {
                k.to_dtype(compute_dtype)?
            } else {
                k
            };
            let v = if v.dtype() != compute_dtype {
                v.to_dtype(compute_dtype)?
            } else {
                v
            };

            let att = (q.matmul(&k.t()?)? / (HEAD_DIM as f64).sqrt())?;
            let att = att.broadcast_add(attention_mask)?;
            let att = candle_nn::ops::softmax_last_dim(&att)?;
            let y = att.matmul(&v)?.contiguous()?;

            // cast back to original input dtype if we upcasted
            if y.dtype() != in_dtype {
                y.to_dtype(in_dtype)?
            } else {
                y
            }
        };

        let y = y
            .transpose(1, 2)?
            .reshape(&[batches, patches, hidden_size])?;
        self.o_proj.forward(&y)
    }
}

struct Mlp {
    fc1: Linear,
    fc2: Linear,
    gelu_coeff: Tensor,
    sqrt_2_over_pi: Tensor,
    one: Tensor,
    half: Tensor,
}

impl Mlp {
    pub fn new(fc1: Linear, fc2: Linear) -> Result<Self> {
        let device = &fc1.weight().device().clone();
        let dtype = fc1.weight().dtype();

        Ok(Self {
            fc1,
            fc2,
            gelu_coeff: Tensor::new(0.044715, device)?.to_dtype(dtype)?,
            sqrt_2_over_pi: Tensor::new(0.7978845608028654, device)?.to_dtype(dtype)?,
            one: Tensor::new(1.0, device)?.to_dtype(dtype)?,
            half: Tensor::new(0.5, device)?.to_dtype(dtype)?,
        })
    }

    /// PyTorch-like GELU activation with `tanh` approximation.
    pub fn gelu_tanh(&self, input: &Tensor) -> Result<Tensor> {
        // Compute: 0.5 * x * (1 + tanh( sqrt(2/π) * (x + 0.044715 * x^3) ))
        let x_cubed = input.powf(3.0)?;
        let inner = (input + x_cubed.broadcast_mul(&self.gelu_coeff)?)?;
        let tanh_arg = inner.broadcast_mul(&self.sqrt_2_over_pi)?;
        let tanh = tanh_arg.tanh()?;
        self.half
            .broadcast_mul(&input.broadcast_mul(&(tanh.broadcast_add(&self.one)?))?)
    }

    pub fn forward(&self, xs: &Tensor, ctx: &mut InferenceContext) -> Result<Tensor> {
        let i = &self.fc1.forward(xs)?;
        ctx.vis_introspector.insert("fc1", i);

        let x = self.gelu_tanh(i)?; // python impl. uses gelu approximated with tanh
        ctx.vis_introspector.insert("mlp_act_fn", &x);

        let o = self.fc2.forward(&x)?;
        ctx.vis_introspector.insert("fc2", &o);

        Ok(o)
    }
}

struct Block {
    self_attn: Attention,
    layer_norm1: LayerNorm,
    mlp: Mlp,
    layer_norm2: LayerNorm,
}

impl Block {
    pub fn new(c: &HashMap<String, Tensor>, id: u8) -> Result<Self> {
        let w = |k| {
            c[&("model.vision_model.encoder.layers.".to_owned()
                + &id.to_string()
                + "."
                + k
                + ".weight")]
                .clone()
        };
        let b = |k| {
            c[&("model.vision_model.encoder.layers.".to_owned()
                + &id.to_string()
                + "."
                + k
                + ".bias")]
                .clone()
        };

        Ok(Self {
            self_attn: Attention::new(
                Linear::new(w("self_attn.q_proj"), Some(b("self_attn.q_proj"))),
                Linear::new(w("self_attn.k_proj"), Some(b("self_attn.k_proj"))),
                Linear::new(w("self_attn.v_proj"), Some(b("self_attn.v_proj"))),
                Linear::new(w("self_attn.out_proj"), Some(b("self_attn.out_proj"))),
            )?,
            layer_norm1: LayerNorm::new(w("layer_norm1"), b("layer_norm1"), 1e-6),
            mlp: Mlp::new(
                Linear::new(w("mlp.fc1"), Some(b("mlp.fc1"))),
                Linear::new(w("mlp.fc2"), Some(b("mlp.fc2"))),
            )?,
            layer_norm2: LayerNorm::new(w("layer_norm2"), b("layer_norm2"), 1e-6),
        })
    }

    pub fn forward(
        &self,
        xs: &Tensor,
        attention_mask: &Tensor,
        ctx: &mut InferenceContext,
    ) -> Result<Tensor> {
        let residual = xs;

        let x = self.layer_norm1.forward(xs)?;
        ctx.vis_introspector.insert("input_layernorm", &x);

        let x = self.self_attn.forward(&x, attention_mask)?;
        ctx.vis_introspector.insert("self_attn", &x);

        let x = (residual + x)?;
        let residual = &x;

        let x = self.layer_norm2.forward(&x)?;
        ctx.vis_introspector.insert("post_layernorm", &x);

        let x = self.mlp.forward(&x, ctx)?;

        residual + x
    }
}

pub struct SmolVision {
    patch_embedding: Conv2d,
    position_embedding: Embedding,
    blocks: Vec<Block>,
    post_layernorm: LayerNorm,
}

impl SmolVision {
    const SUB_PATCH_SIZE: usize = 14;

    pub fn load(c: &HashMap<String, Tensor>) -> Result<Self> {
        Ok(Self {
            patch_embedding: Conv2d::new(
                c["model.vision_model.embeddings.patch_embedding.weight"].clone(),
                Some(c["model.vision_model.embeddings.patch_embedding.bias"].clone()),
                Conv2dConfig {
                    // kernel/patch size are intrinsically defined in the weights
                    padding: 0, // "valid" padding
                    stride: 14, // stride equals patch size (14)
                    dilation: 1,
                    groups: 1,
                    cudnn_fwd_algo: None,
                },
            ),
            position_embedding: Embedding::new(
                c["model.vision_model.embeddings.position_embedding.weight"].clone(),
                1152,
            ),
            blocks: (0u8..=26)
                .map(|id| Block::new(c, id))
                .collect::<Result<Vec<_>>>()?,
            post_layernorm: LayerNorm::new(
                c["model.vision_model.post_layernorm.weight"].clone(),
                c["model.vision_model.post_layernorm.bias"].clone(),
                1e-6,
            ),
        })
    }

    pub fn forward(
        &self,
        pixel_values: &Tensor,
        pixel_attention_masks: &Tensor,
        ctx: &mut InferenceContext,
    ) -> Result<Tensor> {
        let device = pixel_values.device();
        let dtype = self.patch_embedding.weight().dtype();

        // B = patch rows x patch cols (x number of images)
        // pixel_values: B x 3 x PatchHeight x PatchWidth
        // pixel_attention_masks: B x PatchHeight x PatchWidth
        let (batch, _, _) = pixel_attention_masks.dims3()?;
        let patch_attention_masks =
            pixel_attention_mask_to_patch_attention_mask(pixel_attention_masks)?;
        // patch_attention_masks: B x PatchRows x PatchCols x 196

        let mut hidden_states = {
            let patch_embeddings = self
                .patch_embedding
                .forward(&pixel_values.to_dtype(dtype)?)?;

            ctx.vis_introspector
                .insert("patch_embeddings", &patch_embeddings);

            let patch_embeddings = patch_embeddings.flatten_from(2)?.transpose(1, 2)?;

            let position_ids = {
                let raw_ids = Tensor::arange(0u32, 27 * 27, device)?.expand(&[batch, 27 * 27])?;
                (raw_ids * &patch_attention_masks)?
            };
            let position_embeddings = self.position_embedding.forward(&position_ids)?;

            ctx.vis_introspector
                .insert("position_embeddings", &position_embeddings);

            patch_embeddings + position_embeddings
        }?;

        // mask in the same dtype as the attention scores, with -inf on padded patches
        let patch_attention_masks =
            build_attention_mask(&patch_attention_masks, attention_compute_dtype(dtype))?;

        ctx.vis_introspector.start_tracking_depth()?;
        for block in &self.blocks {
            hidden_states = block.forward(&hidden_states, &patch_attention_masks, ctx)?;
            ctx.vis_introspector.increment_depth();
        }
        ctx.vis_introspector.stop_tracking_depth()?;

        self.post_layernorm.forward(&hidden_states)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;
    use rand::{rngs::StdRng, RngExt, SeedableRng};

    /// Seed of the test inputs. Candle cannot seed its CPU `randn`, and with
    /// fresh inputs on every run the F16 error crossed the tolerance on some
    /// draws.
    const INPUT_SEED: u64 = 0;

    /// Bound on the F16-vs-F32 max abs difference of the attention output.
    /// On aarch64 CPUs with FP16, gemm accumulates the F16 projections in F16;
    /// over 500 input seeds that gave 0.0064-0.0145 (p99 0.0127). Ignoring the
    /// padding mask moves the output by 0.32-0.59, far above this bound.
    const F16_TOLERANCE: f32 = 3e-2;

    #[test]
    fn patch_attention_mask_handles_nearly_empty_tile() -> Result<()> {
        let device = Device::Cpu;
        let mut mask_data = vec![0f32; 2 * 384 * 384];

        mask_data[..384 * 384].fill(255.0);

        for y in 0..384 {
            let row_start = 384 * 384 + y * 384;
            mask_data[row_start..row_start + 2].fill(255.0);
        }

        let pixel_masks = Tensor::from_vec(mask_data, &[2, 384, 384], &device)?;
        let patch_masks = pixel_attention_mask_to_patch_attention_mask(&pixel_masks)?;
        let patches = patch_masks.to_vec2::<u32>()?;

        assert_eq!(patches.len(), 2);
        assert_eq!(patches[0].iter().filter(|&&v| v == 1).count(), 27 * 27);
        assert_eq!(patches[1].iter().filter(|&&v| v == 1).count(), 27);
        assert!(patches.iter().all(|tile| tile.contains(&1)));

        Ok(())
    }

    /// `shape` filled with N(0, `std`) samples (Box-Muller) from `rng`.
    fn randn(rng: &mut StdRng, std: f32, shape: &[usize], device: &Device) -> Result<Tensor> {
        let len = shape.iter().product();
        let values = (0..len)
            .map(|_| {
                // 1 - [0, 1) keeps `u1` away from 0, where `ln` diverges
                let u1 = 1.0 - rng.random::<f32>();
                let u2 = rng.random::<f32>();
                std * (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
            })
            .collect::<Vec<f32>>();
        Tensor::from_vec(values, shape, device)
    }

    fn make_inputs() -> Result<(Vec<Tensor>, Tensor, Tensor)> {
        let cpu = Device::Cpu;
        let h = NUM_OF_HEADS * HEAD_DIM;
        let mut rng = StdRng::seed_from_u64(INPUT_SEED);

        let ws = (0..4)
            .map(|_| randn(&mut rng, 0.02, &[h, h], &cpu))
            .collect::<Result<Vec<_>>>()?;

        let x = randn(&mut rng, 1.0, &[1, 8, h], &cpu)?;
        let patch_mask = Tensor::new(&[[1u32, 1, 1, 1, 1, 1, 0, 0]], &cpu)?;

        Ok((ws, x, patch_mask))
    }

    fn run_attention(
        ws: &[Tensor],
        x: &Tensor,
        patch_mask: &Tensor,
        device: &Device,
        weight_dtype: DType,
    ) -> Result<Tensor> {
        let h = NUM_OF_HEADS * HEAD_DIM;
        let compute_dtype = attention_compute_dtype(weight_dtype);

        let mask = build_attention_mask(patch_mask, compute_dtype)?.to_device(device)?;

        let linear = |i: usize| -> Result<Linear> {
            Ok(Linear::new(
                ws[i].to_dtype(weight_dtype)?.to_device(device)?,
                Some(Tensor::zeros(h, weight_dtype, device)?),
            ))
        };

        let out = Attention::new(linear(0)?, linear(1)?, linear(2)?, linear(3)?)?
            .forward(&x.to_dtype(weight_dtype)?.to_device(device)?, &mask)?;

        assert_eq!(out.dtype(), weight_dtype);

        out.to_dtype(DType::F32)?.to_device(&Device::Cpu)
    }

    fn max_abs_diff(a: &Tensor, b: &Tensor) -> Result<f32> {
        (a - b)?.abs()?.max_all()?.to_scalar::<f32>()
    }

    #[test]
    fn attention_mask_matches_compute_dtype_with_neg_inf_on_padding() -> Result<()> {
        assert_eq!(attention_compute_dtype(DType::F16), DType::F32);
        assert_eq!(attention_compute_dtype(DType::F32), DType::F32);
        assert_eq!(attention_compute_dtype(DType::BF16), DType::BF16);

        let cpu = Device::Cpu;
        let patch_mask = Tensor::new(&[[1u32, 1, 0]], &cpu)?;

        for weight_dtype in [DType::F32, DType::F16, DType::BF16] {
            let dtype = attention_compute_dtype(weight_dtype);
            let mask = build_attention_mask(&patch_mask, dtype)?;

            assert_eq!(mask.dims4()?, (1, 1, 3, 3));
            assert_eq!(mask.dtype(), dtype, "{weight_dtype:?}");

            let rows = mask
                .to_dtype(DType::F32)?
                .squeeze(0)?
                .squeeze(0)?
                .to_vec2::<f32>()?;

            for row in rows {
                assert_eq!(row[0], 0.0);
                assert_eq!(row[1], 0.0);
                assert_eq!(row[2], f32::NEG_INFINITY);
            }
        }

        Ok(())
    }

    #[test]
    fn attention_runs_in_f16() -> Result<()> {
        let cpu = Device::Cpu;
        let (ws, x, patch_mask) = make_inputs()?;

        let reference = run_attention(&ws, &x, &patch_mask, &cpu, DType::F32)?;
        let output = run_attention(&ws, &x, &patch_mask, &cpu, DType::F16)?;

        let diff = max_abs_diff(&output, &reference)?;
        println!("F16: max abs diff = {diff}");

        assert!(diff < F16_TOLERANCE, "F16: max abs diff {diff}");

        Ok(())
    }

    #[test]
    #[ignore = "Requires CUDA GPU with native BF16 support"]
    fn attention_runs_in_bf16_cuda() -> Result<()> {
        let cpu = Device::Cpu;
        let gpu = Device::new_cuda(0)?;
        let (ws, x, patch_mask) = make_inputs()?;

        let reference = run_attention(&ws, &x, &patch_mask, &cpu, DType::F32)?;
        let output = run_attention(&ws, &x, &patch_mask, &gpu, DType::BF16)?;

        let diff = max_abs_diff(&output, &reference)?;
        println!("BF16 CUDA: max abs diff = {diff}");

        assert!(diff < 5e-2, "BF16 CUDA: max abs diff {diff}");

        Ok(())
    }
}
