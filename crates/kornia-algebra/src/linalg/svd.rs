// Reference: https://github.com/wi-re/tbtSVD/blob/master/source/SVD.h
use crate::{Mat3AF32, Mat3F32, Mat3F64, QuatF32, QuatF64, Vec3F32, Vec3F64};
// `dev-dependencies` link `std` during `--tests`, exposing inherent `f32`/`f64` float methods.
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use num_traits::Float;

// Re-export the SVD result types for public use
pub use impl_f32::{sort_singular_values, svd3 as svd3_f32, SVD3Set as SVD3SetF32};
pub use impl_f64::{
    sort_singular_values as sort_singular_values_f64, svd3 as svd3_f64, SVD3Set as SVD3SetF64,
};

mod impl_f32 {
    use super::*;

    const GAMMA: f32 = 5.828_427_3;
    const CSTAR: f32 = 0.923_879_5;
    const SSTAR: f32 = 0.382_683_43;
    // Length of an entry pair below which the QR step does not rotate it. It can
    // be this small because `svd3` scales the largest entry near 1, and its square
    // is still a normal `f32`.
    const SVD3_EPSILON: f32 = 1e-12;
    // The Jacobi sweeps stop once every off-diagonal of AᵀA is below this times
    // the geometric mean of its two diagonal entries. A test against the whole
    // diagonal would leave a small block next to a large value unresolved.
    const JACOBI_TOLERANCE: f32 = 1e-5;
    // With 4, about 1 % of random matrices stop before they converge, with
    // singular values off by up to ~1e-4 of σ1.
    const MAX_SWEEPS: usize = 5;

    #[derive(Debug, Clone)]
    /// A simple symmetric 3x3 Matrix class (contains no storage for (0, 1) (0, 2) and (1, 2)
    struct Symmetric3x3 {
        /// The element at row 0, column 0, first diagonal element.
        m_00: f32,
        /// The element at row 1, column 0. equivalent to `m_01`.
        m_10: f32,
        /// The element at row 1, column 1, the second diagonal element.
        m_11: f32,
        /// The element at row 2, column 0. equivalent to `m_02`.
        m_20: f32,
        /// The element at row 2, column 1. equivalent to `m_12`.
        m_21: f32,
        /// The element at row 2, column 2, the third diagonal element.
        m_22: f32,
    }

    impl Symmetric3x3 {
        /// Constructor from a regular Mat3x3 (assuming Mat3x3 exists)
        fn from_mat3x3(mat: &Mat3F32) -> Self {
            let x_axis = mat.x_axis();
            let y_axis = mat.y_axis();
            let z_axis = mat.z_axis();
            Symmetric3x3 {
                m_00: x_axis.x,
                m_10: y_axis.x,
                m_11: y_axis.y,
                m_20: x_axis.z,
                m_21: y_axis.z,
                m_22: z_axis.z,
            }
        }
    }

    #[derive(Debug)]
    /// Helper struct to store 2 floats to avoid OUT parameters on functions
    struct Givens {
        /// The cosine of the angle in the Givens rotation.
        cos_theta: f32,
        /// The sine of the angle in the Givens rotation.
        sin_theta: f32,
    }

    #[derive(Debug)]
    /// Helper struct to store 2 Matrices to avoid OUT parameters on functions
    struct QR3 {
        /// The orthogonal matrix Q from the QR decomposition.
        q: Mat3F32,
        /// The upper triangular matrix R from the QR decomposition.
        r: Mat3F32,
    }

    #[derive(Debug)]
    /// Helper struct to store 3 Matrices to avoid OUT parameters on functions
    pub struct SVD3Set {
        /// The matrix of left singular vectors.
        u: Mat3F32,
        /// The diagonal matrix of singular values.
        s: Mat3F32,
        /// The matrix of right singular vectors.
        v: Mat3F32,
    }

    impl SVD3Set {
        /// Get the left singular vectors matrix.
        #[inline]
        pub fn u(&self) -> &Mat3F32 {
            &self.u
        }
        /// Get the diagonal matrix of singular values.
        #[inline]
        pub fn s(&self) -> &Mat3F32 {
            &self.s
        }
        /// Get the right singular vectors matrix.
        #[inline]
        pub fn v(&self) -> &Mat3F32 {
            &self.v
        }
    }

    /// For an explanation of the math see http://pages.cs.wisc.edu/~sifakis/papers/SVD_TR1690.pdf
    /// Computing the Singular Value Decomposition of 3 x 3 matrices with minimal branching and elementary floating point operations
    /// See Algorithm 2 in reference. Given a matrix A this function returns the givens quaternion (x and w component, y and z are 0)
    #[inline(always)]
    fn approximate_givens_parameters(s_pp: f32, s_qq: f32, s_pq: f32) -> Givens {
        let cos_theta_val = 2.0 * (s_pp - s_qq);
        let sin_theta_val = s_pq;
        let cos_theta2 = cos_theta_val * cos_theta_val;
        let sin_theta2 = sin_theta_val * sin_theta_val;

        if GAMMA * sin_theta2 < cos_theta2 {
            let w = 1.0 / (cos_theta2 + sin_theta2).sqrt();
            Givens {
                cos_theta: w * cos_theta_val,
                sin_theta: w * sin_theta_val,
            }
        } else {
            Givens {
                cos_theta: CSTAR,
                sin_theta: SSTAR,
            }
        }
    }

    #[inline(always)]
    fn conjugate_xy(s: &mut Symmetric3x3, q: &mut QuatF32) {
        // Compute Givens rotation parameters
        let mut g = approximate_givens_parameters(s.m_00, s.m_11, s.m_10);
        let cos_theta2 = g.cos_theta * g.cos_theta;
        let sin_theta2 = g.sin_theta * g.sin_theta;
        let scale = 1.0 / (cos_theta2 + sin_theta2);
        let a = (cos_theta2 - sin_theta2) * scale;
        let b = 2.0 * g.sin_theta * g.cos_theta * scale;

        // cache original matrix elements
        let s00 = s.m_00;
        let s10 = s.m_10;
        let s11 = s.m_11;
        let s20 = s.m_20;
        let s21 = s.m_21;

        // Perform the matrix conjugation
        s.m_00 = a * (a * s00 + b * s10) + b * (a * s10 + b * s11);
        s.m_10 = a * (-b * s00 + a * s10) + b * (-b * s10 + a * s11);
        s.m_11 = -b * (-b * s00 + a * s10) + a * (-b * s10 + a * s11);
        s.m_20 = a * s20 + b * s21;
        s.m_21 = -b * s20 + a * s21;

        // Update the cumulative rotation quaternion using named fields
        let q_arr = q.to_array();
        let tmp_x = q_arr[0] * g.sin_theta;
        let tmp_y = q_arr[1] * g.sin_theta;
        let tmp_z = q_arr[2] * g.sin_theta;
        g.sin_theta *= q_arr[3];

        *q = QuatF32::from_xyzw(
            q_arr[0] * g.cos_theta + tmp_y,
            q_arr[1] * g.cos_theta - tmp_x,
            q_arr[2] * g.cos_theta + g.sin_theta,
            q_arr[3] * g.cos_theta - tmp_z,
        );
    }

    #[inline(always)]
    fn conjugate_yz(s: &mut Symmetric3x3, q: &mut QuatF32) {
        // Compute Givens rotation parameters
        let mut g = approximate_givens_parameters(s.m_11, s.m_22, s.m_21);
        let cos_theta2 = g.cos_theta * g.cos_theta;
        let sin_theta2 = g.sin_theta * g.sin_theta;
        let scale = 1.0 / (cos_theta2 + sin_theta2);
        let a = (cos_theta2 - sin_theta2) * scale;
        let b = 2.0 * g.sin_theta * g.cos_theta * scale;

        // cache original matrix elements
        let s11 = s.m_11;
        let s21 = s.m_21;
        let s22 = s.m_22;
        let s10 = s.m_10;
        let s20 = s.m_20;

        // Perform the matrix conjugation
        s.m_11 = a * (a * s11 + b * s21) + b * (a * s21 + b * s22);
        s.m_21 = a * (-b * s11 + a * s21) + b * (-b * s21 + a * s22);
        s.m_22 = -b * (-b * s11 + a * s21) + a * (-b * s21 + a * s22);
        s.m_10 = a * s10 + b * s20;
        s.m_20 = -b * s10 + a * s20;

        // Update the cumulative rotation quaternion using named fields
        let q_arr = q.to_array();
        let tmp_x = q_arr[0] * g.sin_theta;
        let tmp_y = q_arr[1] * g.sin_theta;
        let tmp_z = q_arr[2] * g.sin_theta;
        g.sin_theta *= q_arr[3];

        *q = QuatF32::from_xyzw(
            q_arr[0] * g.cos_theta + g.sin_theta,
            q_arr[1] * g.cos_theta + tmp_z,
            q_arr[2] * g.cos_theta - tmp_y,
            q_arr[3] * g.cos_theta - tmp_x,
        );
    }

    #[inline(always)]
    fn conjugate_xz(s: &mut Symmetric3x3, q: &mut QuatF32) {
        // Compute Givens rotation parameters
        let mut g = approximate_givens_parameters(s.m_22, s.m_00, s.m_20);
        let cos_theta2 = g.cos_theta * g.cos_theta;
        let sin_theta2 = g.sin_theta * g.sin_theta;
        let scale = 1.0 / (cos_theta2 + sin_theta2);
        let a = (cos_theta2 - sin_theta2) * scale;
        let b = 2.0 * g.sin_theta * g.cos_theta * scale;

        // cache original matrix elements
        let s00 = s.m_00;
        let s20 = s.m_20;
        let s22 = s.m_22;
        let s10 = s.m_10;
        let s21 = s.m_21;

        // Perform the matrix conjugation
        s.m_22 = a * (a * s22 + b * s20) + b * (a * s20 + b * s00);
        s.m_20 = a * (-b * s22 + a * s20) + b * (-b * s20 + a * s00);
        s.m_00 = -b * (-b * s22 + a * s20) + a * (-b * s20 + a * s00);
        s.m_21 = a * s21 + b * s10;
        s.m_10 = -b * s21 + a * s10;

        // Update the cumulative rotation quaternion
        let q_arr = q.to_array();
        let tmp_x = q_arr[0] * g.sin_theta;
        let tmp_y = q_arr[1] * g.sin_theta;
        let tmp_z = q_arr[2] * g.sin_theta;
        g.sin_theta *= q_arr[3];

        *q = QuatF32::from_xyzw(
            q_arr[0] * g.cos_theta - tmp_z,
            q_arr[1] * g.cos_theta + g.sin_theta,
            q_arr[2] * g.cos_theta + tmp_x,
            q_arr[3] * g.cos_theta - tmp_y,
        );
    }

    fn jacobi_eigenanalysis(mut s: Symmetric3x3) -> Mat3F32 {
        let mut q = QuatF32::from_xyzw(0.0, 0.0, 0.0, 1.0);
        for _i in 0..MAX_SWEEPS {
            conjugate_xy(&mut s, &mut q);
            conjugate_yz(&mut s, &mut q);
            conjugate_xz(&mut s, &mut q);

            let tol_sq = JACOBI_TOLERANCE * JACOBI_TOLERANCE;
            if s.m_10 * s.m_10 <= tol_sq * (s.m_00 * s.m_11)
                && s.m_20 * s.m_20 <= tol_sq * (s.m_00 * s.m_22)
                && s.m_21 * s.m_21 <= tol_sq * (s.m_11 * s.m_22)
            {
                break;
            }
        }
        // Convert quaternion to matrix using Mat3AF32 which has from_quat, then convert to Mat3F32
        // Givens parameters of columns ~1e-10 of the largest one are subnormal and
        // lose precision, which leaves `q` off unit length.
        let mat3a = Mat3AF32::from_quat(q.normalize());
        let x_axis_a = mat3a.x_axis();
        let y_axis_a = mat3a.y_axis();
        let z_axis_a = mat3a.z_axis();
        Mat3F32::from_cols(
            Vec3F32::new(x_axis_a.x, x_axis_a.y, x_axis_a.z),
            Vec3F32::new(y_axis_a.x, y_axis_a.y, y_axis_a.z),
            Vec3F32::new(z_axis_a.x, z_axis_a.y, z_axis_a.z),
        )
    }

    /// Helper function used to swap X with Y and Y with X if c == true
    #[inline(always)]
    fn cond_swap(c: bool, x: &mut f32, y: &mut f32) {
        let z = *x;
        if c {
            *x = *y;
            *y = z;
        }
    }

    /// Helper function to conditionally swap two Vec3s
    #[inline(always)]
    fn cond_swap_vec3(c: bool, x: &mut Vec3F32, y: &mut Vec3F32) {
        let z = *x;
        if c {
            *x = *y;
            *y = z;
        }
    }

    /// Helper function to conditionally negate a Vec3
    #[inline(always)]
    fn cond_negate_vec3(c: bool, v: &mut Vec3F32) {
        let mask = 0_i32.wrapping_sub(c as i32) as u32;
        let sign_mask = 0x8000_0000u32;

        let neg_mask = mask & sign_mask;
        *v = Vec3F32::new(
            f32::from_bits(v.x.to_bits() ^ neg_mask),
            f32::from_bits(v.y.to_bits() ^ neg_mask),
            f32::from_bits(v.z.to_bits() ^ neg_mask),
        );
    }

    /// Sorts the singular values in descending order and adjusts the corresponding singular vectors accordingly
    #[inline(always)]
    pub fn sort_singular_values(b: &mut Mat3F32, v: &mut Mat3F32) {
        let mut b_x = b.x_axis();
        let mut b_y = b.y_axis();
        let mut b_z = b.z_axis();
        let mut v_x = v.x_axis();
        let mut v_y = v.y_axis();
        let mut v_z = v.z_axis();
        let mut rho1 = b_x.length() * b_x.length();
        let mut rho2 = b_y.length() * b_y.length();
        let mut rho3 = b_z.length() * b_z.length();

        // First comparison (rho1, rho2)
        let c1 = rho1 < rho2;
        cond_swap(c1, &mut rho1, &mut rho2);
        cond_swap_vec3(c1, &mut b_x, &mut b_y);
        cond_swap_vec3(c1, &mut v_x, &mut v_y);
        cond_negate_vec3(c1, &mut b_y);
        cond_negate_vec3(c1, &mut v_y);

        // Second comparison (rho1, rho3)
        let c2 = rho1 < rho3;
        cond_swap(c2, &mut rho1, &mut rho3);
        cond_swap_vec3(c2, &mut b_x, &mut b_z);
        cond_swap_vec3(c2, &mut v_x, &mut v_z);
        cond_negate_vec3(c2, &mut b_z);
        cond_negate_vec3(c2, &mut v_z);

        // Third comparison (rho2, rho3)
        let c3 = rho2 < rho3;
        cond_swap_vec3(c3, &mut b_y, &mut b_z);
        cond_swap_vec3(c3, &mut v_y, &mut v_z);
        cond_negate_vec3(c3, &mut b_z);
        cond_negate_vec3(c3, &mut v_z);

        // Update matrices with swapped vectors
        *b = Mat3F32::from_cols(b_x, b_y, b_z);
        *v = Mat3F32::from_cols(v_x, v_y, v_z);
    }

    /// Implementation of Algorithm 4
    #[inline(always)]
    fn qr_givens_quaternion(a1: f32, a2: f32) -> Givens {
        let epsilon = SVD3_EPSILON;
        let rho = (a1 * a1 + a2 * a2).sqrt();

        let mut g = Givens {
            cos_theta: a1.abs() + f32::max(rho, epsilon),
            sin_theta: if rho > epsilon { a2 } else { 0.0 },
        };

        let b = a1 < 0.0;
        cond_swap(b, &mut g.sin_theta, &mut g.cos_theta);

        let w = (g.cos_theta * g.cos_theta + g.sin_theta * g.sin_theta)
            .sqrt()
            .recip();
        g.cos_theta *= w;
        g.sin_theta *= w;
        g
    }

    /// Implements a QR decomposition of a Matrix using Givens rotations
    fn qr_decomposition(b_mat: &mut Mat3F32) -> QR3 {
        let mut x_axis = b_mat.x_axis();
        let mut y_axis = b_mat.y_axis();
        let mut z_axis = b_mat.z_axis();
        let g1 = qr_givens_quaternion(x_axis.x, x_axis.y);
        let rot_c = -2.0 * g1.sin_theta * g1.sin_theta + 1.0; // cos(2*theta)
        let rot_s = 2.0 * g1.cos_theta * g1.sin_theta; // sin(2*theta)

        // Apply Q1.T to B (row-wise operation on rows 0 and 1)
        let val_row0 = x_axis.x;
        let val_row1 = x_axis.y;
        x_axis.x = rot_c * val_row0 + rot_s * val_row1;
        x_axis.y = -rot_s * val_row0 + rot_c * val_row1;
        let val_row0 = y_axis.x;
        let val_row1 = y_axis.y;
        y_axis.x = rot_c * val_row0 + rot_s * val_row1;
        y_axis.y = -rot_s * val_row0 + rot_c * val_row1;
        let val_row0 = z_axis.x;
        let val_row1 = z_axis.y;
        z_axis.x = rot_c * val_row0 + rot_s * val_row1;
        z_axis.y = -rot_s * val_row0 + rot_c * val_row1;

        // --- Second Givens rotation to zero out b[2][0] (affects rows 0 and 2) ---
        let g2 = qr_givens_quaternion(x_axis.x, x_axis.z);
        let rot_c = -2.0 * g2.sin_theta * g2.sin_theta + 1.0;
        let rot_s = 2.0 * g2.cos_theta * g2.sin_theta;

        // Apply Q2.T to (Q1.T * B)
        let val_row0 = x_axis.x;
        let val_row2 = x_axis.z;
        x_axis.x = rot_c * val_row0 + rot_s * val_row2;
        x_axis.z = -rot_s * val_row0 + rot_c * val_row2;
        let val_row0 = y_axis.x;
        let val_row2 = y_axis.z;
        y_axis.x = rot_c * val_row0 + rot_s * val_row2;
        y_axis.z = -rot_s * val_row0 + rot_c * val_row2;
        let val_row0 = z_axis.x;
        let val_row2 = z_axis.z;
        z_axis.x = rot_c * val_row0 + rot_s * val_row2;
        z_axis.z = -rot_s * val_row0 + rot_c * val_row2;

        // --- Third Givens rotation to zero out b[2][1] (affects rows 1 and 2) ---
        let g3 = qr_givens_quaternion(y_axis.y, y_axis.z);
        let rot_c = -2.0 * g3.sin_theta * g3.sin_theta + 1.0;
        let rot_s = 2.0 * g3.cos_theta * g3.sin_theta;

        // Apply Q3.T to (Q2.T * Q1.T * B)
        let val_row1 = x_axis.y;
        let val_row2 = x_axis.z;
        x_axis.y = rot_c * val_row1 + rot_s * val_row2;
        x_axis.z = -rot_s * val_row1 + rot_c * val_row2;
        let val_row1 = y_axis.y;
        let val_row2 = y_axis.z;
        y_axis.y = rot_c * val_row1 + rot_s * val_row2;
        y_axis.z = -rot_s * val_row1 + rot_c * val_row2;
        let val_row1 = z_axis.y;
        let val_row2 = z_axis.z;
        z_axis.y = rot_c * val_row1 + rot_s * val_row2;
        z_axis.z = -rot_s * val_row1 + rot_c * val_row2;

        let r = Mat3F32::from_cols(x_axis, y_axis, z_axis);
        *b_mat = r;

        // --- Construct Q = Q1 * Q2 * Q3 ---
        let rot_c1 = -2.0 * g1.sin_theta * g1.sin_theta + 1.0;
        let rot_s1 = 2.0 * g1.cos_theta * g1.sin_theta;
        let rot_c2 = -2.0 * g2.sin_theta * g2.sin_theta + 1.0;
        let rot_s2 = 2.0 * g2.cos_theta * g2.sin_theta;
        let rot_c3 = -2.0 * g3.sin_theta * g3.sin_theta + 1.0;
        let rot_s3 = 2.0 * g3.cos_theta * g3.sin_theta;

        let q1 = Mat3F32::from_cols(
            Vec3F32::new(rot_c1, rot_s1, 0.0),
            Vec3F32::new(-rot_s1, rot_c1, 0.0),
            Vec3F32::new(0.0, 0.0, 1.0),
        );

        let q2 = Mat3F32::from_cols(
            Vec3F32::new(rot_c2, 0.0, rot_s2),
            Vec3F32::new(0.0, 1.0, 0.0),
            Vec3F32::new(-rot_s2, 0.0, rot_c2),
        );

        let q3 = Mat3F32::from_cols(
            Vec3F32::new(1.0, 0.0, 0.0),
            Vec3F32::new(0.0, rot_c3, rot_s3),
            Vec3F32::new(0.0, -rot_s3, rot_c3),
        );

        let q = q1 * q2 * q3;
        QR3 { q, r }
    }

    /// Power of two that brings the largest entry of `a` near 1, and its inverse.
    ///
    /// Scaling by them only changes exponents, so it adds no rounding error, except
    /// that entries far below the largest one can underflow to zero.
    #[inline(always)]
    fn power_of_two_scale(a: &Mat3F32) -> (f32, f32) {
        // Without the sign bit, float bits order like magnitudes.
        let max_bits = a
            .to_cols_array()
            .iter()
            .fold(0, |m: u32, x| m.max(x.to_bits() & 0x7fff_ffff));
        // The clamp keeps both factors normal, also for zero, subnormal and
        // non-finite entries.
        let exponent = (max_bits >> 23).clamp(1, 253);
        (
            f32::from_bits((254 - exponent) << 23),
            f32::from_bits(exponent << 23),
        )
    }

    /// SVD of a 3x3 matrix: `a = U * S * V^T`.
    ///
    /// # Arguments
    ///
    /// * `a` - The matrix to decompose.
    ///
    /// # Returns
    ///
    /// An [`SVD3Set`] with orthonormal `U`, a rotation `V` (determinant +1) and
    /// `S` holding the singular values on its diagonal, non-negative and in
    /// descending order up to rounding. The singular values are accurate to ~1e-6
    /// of the largest one, σ1, on random input. `S` is the R factor of a QR step,
    /// so its off-diagonal entries are not exactly zero: on random input they are
    /// ~1e-6 of σ1 on average and ~1e-5 at most, and up to ~1e-3 on
    /// ill-conditioned input.
    ///
    /// The accuracy does not depend on the scale of `a`, as long as its largest
    /// entry is a normal `f32`. It does depend on the conditioning: V comes from
    /// AᵀA, so in general singular values below ~1e-3 of σ1 keep few correct digits. A singular value above `f32::MAX` is returned as infinity.
    ///
    /// # Errors
    ///
    /// This function is infallible.
    pub fn svd3(a: &Mat3F32) -> SVD3Set {
        // The Givens and QR steps square entries and compare them with absolute
        // thresholds, so they need an input near 1. U and V do not depend on the
        // scale, and S scales back.
        let (scale, inv_scale) = power_of_two_scale(a);
        let a = *a * scale;
        let at_a = a.transpose() * a;
        let mut v = jacobi_eigenanalysis(Symmetric3x3::from_mat3x3(&at_a));
        // Compute B = A * V
        let mut b = a * v;

        // Sort the singular values
        sort_singular_values(&mut b, &mut v);

        // Perform QR decomposition on B to get Q and R
        let qr = qr_decomposition(&mut b);

        let mut u = qr.q;
        let mut s = qr.r;

        let mut s_x = s.x_axis();
        let mut s_y = s.y_axis();
        let mut s_z = s.z_axis();
        let cond_x = s_x.x < 0.0;
        let cond_y = s_y.y < 0.0;
        let cond_z = s_z.z < 0.0;

        let mut u_x = u.x_axis();
        let mut u_y = u.y_axis();
        let mut u_z = u.z_axis();
        cond_negate_vec3(cond_x, &mut u_x);
        cond_negate_vec3(cond_y, &mut u_y);
        cond_negate_vec3(cond_z, &mut u_z);
        u = Mat3F32::from_cols(u_x, u_y, u_z);

        s_x.x = s_x.x.abs();
        s_y.y = s_y.y.abs();
        s_z.z = s_z.z.abs();
        s = Mat3F32::from_cols(s_x, s_y, s_z) * inv_scale;

        // Return the SVD result
        SVD3Set { u, s, v }
    }
}

mod impl_f64 {
    use super::*;

    const EPSILON: f64 = 1e-15;
    // Maximum residual correlation between any two columns after a sweep.
    const JACOBI_TOLERANCE: f64 = 1e-13;
    // Standard Jacobi rotation requires more sweeps for f64 Exact Givens
    // to ensure convergence without hitting the limit prematurely.
    const MAX_SWEEPS: usize = 20;

    #[derive(Debug, Clone, Copy)]
    struct Symmetric3x3 {
        m_00: f64,
        m_10: f64,
        m_20: f64,
        m_11: f64,
        m_21: f64,
        m_22: f64,
    }

    impl Symmetric3x3 {
        fn from_mat3x3(m: &Mat3F64) -> Self {
            let x_axis = m.x_axis;
            let y_axis = m.y_axis;
            let z_axis = m.z_axis;
            Self {
                m_00: x_axis.dot(x_axis),
                m_10: x_axis.dot(y_axis),
                m_20: x_axis.dot(z_axis),
                m_11: y_axis.dot(y_axis),
                m_21: y_axis.dot(z_axis),
                m_22: z_axis.dot(z_axis),
            }
        }
    }

    /// Cosine and sine of the Jacobi rotation that zeroes the off-diagonal
    /// `apq` of the symmetric 2×2 block `[[app, apq], [apq, aqq]]`.
    #[inline(always)]
    fn exact_givens(app: f64, aqq: f64, apq: f64) -> (f64, f64) {
        if apq.abs() <= EPSILON * (app.abs() + aqq.abs()) {
            return (1.0, 0.0);
        }
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + tau.hypot(1.0))
        } else {
            -1.0 / (-tau + tau.hypot(1.0))
        };
        let c = 1.0 / t.hypot(1.0);
        let s = c * t;
        (c, s)
    }

    #[derive(Debug, Clone)]
    pub struct SVD3Set {
        u: Mat3F64,
        s: Mat3F64,
        v: Mat3F64,
    }

    impl SVD3Set {
        #[inline]
        pub fn u(&self) -> &Mat3F64 {
            &self.u
        }
        #[inline]
        pub fn s(&self) -> &Mat3F64 {
            &self.s
        }
        #[inline]
        pub fn v(&self) -> &Mat3F64 {
            &self.v
        }
    }

    /// Helper to compute the right singular vectors (V) using Exact Givens sweeps
    #[inline]
    fn compute_v_quat(s_mat: &mut Symmetric3x3) -> QuatF64 {
        let mut q_accum = QuatF64::IDENTITY;

        for _sweep in 0..MAX_SWEEPS {
            {
                let (c, si) = exact_givens(s_mat.m_00, s_mat.m_11, s_mat.m_10);
                let s00 = s_mat.m_00;
                let s01 = s_mat.m_10;
                let s11 = s_mat.m_11;
                let s02 = s_mat.m_20;
                let s12 = s_mat.m_21;
                s_mat.m_00 = c * c * s00 - 2.0 * c * si * s01 + si * si * s11;
                s_mat.m_11 = si * si * s00 + 2.0 * c * si * s01 + c * c * s11;
                s_mat.m_10 = 0.0;
                s_mat.m_20 = c * s02 - si * s12;
                s_mat.m_21 = si * s02 + c * s12;
                let ch = ((1.0 + c) / 2.0).sqrt();
                let sh = -si / (2.0 * ch);
                let q = q_accum.to_array();
                q_accum = QuatF64::from_xyzw(
                    q[0] * ch + q[1] * sh,
                    q[1] * ch - q[0] * sh,
                    q[2] * ch + q[3] * sh,
                    q[3] * ch - q[2] * sh,
                );
            }
            {
                let (c, si) = exact_givens(s_mat.m_11, s_mat.m_22, s_mat.m_21);
                let s11 = s_mat.m_11;
                let s12 = s_mat.m_21;
                let s22 = s_mat.m_22;
                let s01 = s_mat.m_10;
                let s02 = s_mat.m_20;
                s_mat.m_11 = c * c * s11 - 2.0 * c * si * s12 + si * si * s22;
                s_mat.m_22 = si * si * s11 + 2.0 * c * si * s12 + c * c * s22;
                s_mat.m_21 = 0.0;
                s_mat.m_10 = c * s01 - si * s02;
                s_mat.m_20 = si * s01 + c * s02;
                let ch = ((1.0 + c) / 2.0).sqrt();
                let sh = -si / (2.0 * ch);
                let q = q_accum.to_array();
                q_accum = QuatF64::from_xyzw(
                    q[0] * ch + q[3] * sh,
                    q[1] * ch + q[2] * sh,
                    q[2] * ch - q[1] * sh,
                    q[3] * ch - q[0] * sh,
                );
            }
            {
                let (c, si) = exact_givens(s_mat.m_00, s_mat.m_22, s_mat.m_20);
                let s00 = s_mat.m_00;
                let s02 = s_mat.m_20;
                let s22 = s_mat.m_22;
                let s01 = s_mat.m_10;
                let s12 = s_mat.m_21;
                s_mat.m_00 = c * c * s00 - 2.0 * c * si * s02 + si * si * s22;
                s_mat.m_22 = si * si * s00 + 2.0 * c * si * s02 + c * c * s22;
                s_mat.m_20 = 0.0;
                s_mat.m_10 = c * s01 - si * s12;
                s_mat.m_21 = si * s01 + c * s12;
                let ch = ((1.0 + c) / 2.0).sqrt();
                let sh = si / (2.0 * ch);
                let q = q_accum.to_array();
                q_accum = QuatF64::from_xyzw(
                    q[0] * ch - q[2] * sh,
                    q[1] * ch + q[3] * sh,
                    q[2] * ch + q[0] * sh,
                    q[3] * ch - q[1] * sh,
                );
            }

            // Normalize quaternion once per sweep to balance orthogonality and performance
            let len = q_accum.length();
            debug_assert!(
                (len - 1.0).abs() < 0.1,
                "Quaternion drift detected in compute_v_quat: length={}",
                len
            );
            q_accum = q_accum.normalize();

            // The last rotation zeroed m_20. Scale the two remaining entries
            // by their own column norms so a large third column cannot mask
            // either residual. Take square roots before multiplying to avoid
            // overflow or underflow in the product of squared norms.
            let tol_y = JACOBI_TOLERANCE * s_mat.m_11.abs().sqrt();
            if s_mat.m_10.abs() <= tol_y * s_mat.m_00.abs().sqrt()
                && s_mat.m_21.abs() <= tol_y * s_mat.m_22.abs().sqrt()
            {
                break;
            }
        }

        q_accum
    }

    #[derive(Debug)]
    struct GivensF64 {
        cos_theta: f64,
        sin_theta: f64,
    }

    #[derive(Debug)]
    struct QR3F64 {
        q: Mat3F64,
        r: Mat3F64,
    }

    /// Givens rotation that zeroes `a2` against `a1` (Algorithm 4).
    #[inline(always)]
    fn qr_givens_quaternion(a1: f64, a2: f64) -> GivensF64 {
        // `hypot` and an exact-zero test instead of an absolute threshold, so
        // small inputs are rotated like large ones.
        let rho = a1.hypot(a2);
        if rho == 0.0 {
            return GivensF64 {
                cos_theta: 1.0,
                sin_theta: 0.0,
            };
        }
        // Divide by `rho` first: the terms stay in [1, 2] and [-1, 1], so the
        // `recip` below cannot overflow for subnormal inputs.
        let mut g = GivensF64 {
            cos_theta: a1.abs() / rho + 1.0,
            sin_theta: a2 / rho,
        };

        if a1 < 0.0 {
            core::mem::swap(&mut g.sin_theta, &mut g.cos_theta);
        }

        // Both terms are bounded after the divide above, so the plain sum of
        // squares can neither overflow nor underflow.
        let w = (g.cos_theta * g.cos_theta + g.sin_theta * g.sin_theta)
            .sqrt()
            .recip();
        g.cos_theta *= w;
        g.sin_theta *= w;
        g
    }

    fn qr_decomposition(b_mat: &mut Mat3F64) -> QR3F64 {
        let mut x_axis = b_mat.x_axis;
        let mut y_axis = b_mat.y_axis;
        let mut z_axis = b_mat.z_axis;

        // First Givens rotation to zero out b[1][0]
        let g1 = qr_givens_quaternion(x_axis.x, x_axis.y);
        let rot_c = -2.0 * g1.sin_theta * g1.sin_theta + 1.0;
        let rot_s = 2.0 * g1.cos_theta * g1.sin_theta;

        let val_row0 = x_axis.x;
        let val_row1 = x_axis.y;
        x_axis.x = rot_c * val_row0 + rot_s * val_row1;
        x_axis.y = -rot_s * val_row0 + rot_c * val_row1;
        let val_row0 = y_axis.x;
        let val_row1 = y_axis.y;
        y_axis.x = rot_c * val_row0 + rot_s * val_row1;
        y_axis.y = -rot_s * val_row0 + rot_c * val_row1;
        let val_row0 = z_axis.x;
        let val_row1 = z_axis.y;
        z_axis.x = rot_c * val_row0 + rot_s * val_row1;
        z_axis.y = -rot_s * val_row0 + rot_c * val_row1;

        // Second Givens rotation to zero out b[2][0]
        let g2 = qr_givens_quaternion(x_axis.x, x_axis.z);
        let rot_c = -2.0 * g2.sin_theta * g2.sin_theta + 1.0;
        let rot_s = 2.0 * g2.cos_theta * g2.sin_theta;

        let val_row0 = x_axis.x;
        let val_row2 = x_axis.z;
        x_axis.x = rot_c * val_row0 + rot_s * val_row2;
        x_axis.z = -rot_s * val_row0 + rot_c * val_row2;
        let val_row0 = y_axis.x;
        let val_row2 = y_axis.z;
        y_axis.x = rot_c * val_row0 + rot_s * val_row2;
        y_axis.z = -rot_s * val_row0 + rot_c * val_row2;
        let val_row0 = z_axis.x;
        let val_row2 = z_axis.z;
        z_axis.x = rot_c * val_row0 + rot_s * val_row2;
        z_axis.z = -rot_s * val_row0 + rot_c * val_row2;

        // Third Givens rotation to zero out b[2][1]
        let g3 = qr_givens_quaternion(y_axis.y, y_axis.z);
        let rot_c = -2.0 * g3.sin_theta * g3.sin_theta + 1.0;
        let rot_s = 2.0 * g3.cos_theta * g3.sin_theta;

        let val_row1 = x_axis.y;
        let val_row2 = x_axis.z;
        x_axis.y = rot_c * val_row1 + rot_s * val_row2;
        x_axis.z = -rot_s * val_row1 + rot_c * val_row2;
        let val_row1 = y_axis.y;
        let val_row2 = y_axis.z;
        y_axis.y = rot_c * val_row1 + rot_s * val_row2;
        y_axis.z = -rot_s * val_row1 + rot_c * val_row2;
        let val_row1 = z_axis.y;
        let val_row2 = z_axis.z;
        z_axis.y = rot_c * val_row1 + rot_s * val_row2;
        z_axis.z = -rot_s * val_row1 + rot_c * val_row2;

        let r = Mat3F64::from_cols(x_axis.into(), y_axis.into(), z_axis.into());
        *b_mat = r;

        let rot_c1 = -2.0 * g1.sin_theta * g1.sin_theta + 1.0;
        let rot_s1 = 2.0 * g1.cos_theta * g1.sin_theta;
        let rot_c2 = -2.0 * g2.sin_theta * g2.sin_theta + 1.0;
        let rot_s2 = 2.0 * g2.cos_theta * g2.sin_theta;
        let rot_c3 = -2.0 * g3.sin_theta * g3.sin_theta + 1.0;
        let rot_s3 = 2.0 * g3.cos_theta * g3.sin_theta;

        let q1 = Mat3F64::from_cols(
            Vec3F64::new(rot_c1, rot_s1, 0.0),
            Vec3F64::new(-rot_s1, rot_c1, 0.0),
            Vec3F64::new(0.0, 0.0, 1.0),
        );
        let q2 = Mat3F64::from_cols(
            Vec3F64::new(rot_c2, 0.0, rot_s2),
            Vec3F64::new(0.0, 1.0, 0.0),
            Vec3F64::new(-rot_s2, 0.0, rot_c2),
        );
        let q3 = Mat3F64::from_cols(
            Vec3F64::new(1.0, 0.0, 0.0),
            Vec3F64::new(0.0, rot_c3, rot_s3),
            Vec3F64::new(0.0, -rot_s3, rot_c3),
        );

        QR3F64 { q: q1 * q2 * q3, r }
    }

    pub fn sort_singular_values(b: &mut Mat3F64, v: &mut Mat3F64) {
        let mut b_x = b.x_axis;
        let mut b_y = b.y_axis;
        let mut b_z = b.z_axis;
        let mut v_x = v.x_axis;
        let mut v_y = v.y_axis;
        let mut v_z = v.z_axis;
        let mut rho1 = b_x.dot(b_x);
        let mut rho2 = b_y.dot(b_y);
        let mut rho3 = b_z.dot(b_z);

        if rho1 < rho2 {
            core::mem::swap(&mut rho1, &mut rho2);
            core::mem::swap(&mut b_x, &mut b_y);
            core::mem::swap(&mut v_x, &mut v_y);
            b_y = -b_y;
            v_y = -v_y;
        }
        if rho1 < rho3 {
            core::mem::swap(&mut rho1, &mut rho3);
            core::mem::swap(&mut b_x, &mut b_z);
            core::mem::swap(&mut v_x, &mut v_z);
            b_z = -b_z;
            v_z = -v_z;
        }
        if rho2 < rho3 {
            core::mem::swap(&mut b_y, &mut b_z);
            core::mem::swap(&mut v_y, &mut v_z);
            b_z = -b_z;
            v_z = -v_z;
        }
        *b = Mat3F64::from_cols(b_x.into(), b_y.into(), b_z.into());
        *v = Mat3F64::from_cols(v_x.into(), v_y.into(), v_z.into());
    }

    /// SVD of a 3x3 matrix: `mat = U * S * V^T`.
    ///
    /// # Arguments
    ///
    /// * `mat` - The matrix to decompose.
    ///
    /// # Returns
    ///
    /// An [`SVD3Set`] with orthonormal `U`, a rotation `V` (determinant +1) and
    /// `S` holding the singular values on its diagonal, non-negative and in
    /// descending order. `S` is the transpose of the R factor of a QR step, so
    /// its off-diagonal entries can retain rounding error. The Jacobi stopping
    /// test scales each residual by the norms of its two columns, so a large
    /// column cannot hide a residual between two small columns.
    ///
    /// Accurate for entries between about 1e-154 and 5e153 in magnitude. Above
    /// that, AᵀA overflows: up to about 1.6e154 the result can be finite but
    /// wrong, and beyond that it is NaN in release builds while debug builds
    /// hit the quaternion-drift `debug_assert`. Below 1e-154 AᵀA is
    /// subnormal and accuracy degrades; below about 1e-162 it underflows to
    /// zero, so `V` stays the identity and `S` is neither diagonal nor sorted.
    ///
    /// # Errors
    ///
    /// This function is infallible.
    pub fn svd3(mat: &Mat3F64) -> SVD3Set {
        // `from_mat3x3` already forms the Gram matrix AᵀA from the columns of A.
        let mut s_mat = Symmetric3x3::from_mat3x3(mat);
        let q = compute_v_quat(&mut s_mat);
        let mut v_mat = Mat3F64::from_quat(q);

        let mut b = *mat * v_mat;
        sort_singular_values(&mut b, &mut v_mat);

        // Use QR decomposition of B to obtain an orthonormal U and upper-triangular S,
        // instead of inferring U directly from B's columns via ad-hoc normalization.
        let qr = qr_decomposition(&mut b);

        let mut u = qr.q;
        let mut s = qr.r;

        let s_x = s.x_axis;
        let s_y = s.y_axis;
        let s_z = s.z_axis;
        let mut u_x = u.x_axis;
        let mut u_y = u.y_axis;
        let mut u_z = u.z_axis;

        if s_x.x < 0.0 {
            u_x = -u_x;
        }
        if s_y.y < 0.0 {
            u_y = -u_y;
        }
        if s_z.z < 0.0 {
            u_z = -u_z;
        }

        u = Mat3F64::from_cols(u_x.into(), u_y.into(), u_z.into());
        s = Mat3F64::from_cols(
            Vec3F64::new(s_x.x.abs(), s_y.x, s_z.x),
            Vec3F64::new(s_x.y, s_y.y.abs(), s_z.y),
            Vec3F64::new(s_x.z, s_y.z, s_z.z.abs()),
        );

        SVD3Set { u, s, v: v_mat }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Mat3F32, Mat3F64, Vec3F32, Vec3F64};
    use std::vec::Vec;

    const TEST_EPSILON_F32: f32 = 1e-5;
    const TEST_EPSILON_F32_STRICT: f32 = 1e-6;
    const TEST_EPSILON_F64: f64 = 1e-10;
    const TEST_S_OFF_DIAGONAL_F32: f32 = 5e-5;
    const TEST_SINGULAR_VALUE_F32: f32 = 2e-6;

    fn verify_svd_properties_f32(a: &Mat3F32, svd: &SVD3SetF32, epsilon: f32) {
        let u = *svd.u();
        let s = *svd.s();
        let v = *svd.v();
        let reconstruction = u * s * v.transpose();
        // Check reconstruction
        let diff = *a - reconstruction;
        assert!(
            diff.x_axis().length() < epsilon,
            "Reconstruction error (x): {:?}",
            diff
        );
        assert!(
            diff.y_axis().length() < epsilon,
            "Reconstruction error (y): {:?}",
            diff
        );
        assert!(
            diff.z_axis().length() < epsilon,
            "Reconstruction error (z): {:?}",
            diff
        );

        // Check orthogonality U
        let u_t_u = u.transpose() * u;
        let diff_u = u_t_u - Mat3F32::IDENTITY;
        assert!(
            diff_u.x_axis().length() < epsilon,
            "U orthogonality error (x)"
        );
        assert!(
            diff_u.y_axis().length() < epsilon,
            "U orthogonality error (y)"
        );
        assert!(
            diff_u.z_axis().length() < epsilon,
            "U orthogonality error (z)"
        );

        // Check orthogonality V
        let v_t_v = v.transpose() * v;
        let diff_v = v_t_v - Mat3F32::IDENTITY;
        assert!(
            diff_v.x_axis().length() < epsilon,
            "V orthogonality error (x)"
        );
        assert!(
            diff_v.y_axis().length() < epsilon,
            "V orthogonality error (y)"
        );
        assert!(
            diff_v.z_axis().length() < epsilon,
            "V orthogonality error (z)"
        );
    }

    fn verify_svd_properties_f64(a: &Mat3F64, svd: &SVD3SetF64, epsilon: f64) {
        let u = *svd.u();
        let s = *svd.s();
        let v = *svd.v();
        let reconstruction = u * s * v.transpose();
        // Check reconstruction
        let diff = *a - reconstruction;
        assert!(
            diff.x_axis().length() < epsilon,
            "Reconstruction error (x): {:?}",
            diff
        );
        assert!(
            diff.y_axis().length() < epsilon,
            "Reconstruction error (y): {:?}",
            diff
        );
        assert!(
            diff.z_axis().length() < epsilon,
            "Reconstruction error (z): {:?}",
            diff
        );

        // Check orthogonality U
        let u_t_u = u.transpose() * u;
        let diff_u = u_t_u - Mat3F64::IDENTITY;
        assert!(
            diff_u.x_axis().length() < epsilon,
            "U orthogonality error (x)"
        );
        assert!(
            diff_u.y_axis().length() < epsilon,
            "U orthogonality error (y)"
        );
        assert!(
            diff_u.z_axis().length() < epsilon,
            "U orthogonality error (z)"
        );

        // Check orthogonality V
        let v_t_v = v.transpose() * v;
        let diff_v = v_t_v - Mat3F64::IDENTITY;
        assert!(
            diff_v.x_axis().length() < epsilon,
            "V orthogonality error (x)"
        );
        assert!(
            diff_v.y_axis().length() < epsilon,
            "V orthogonality error (y)"
        );
        assert!(
            diff_v.z_axis().length() < epsilon,
            "V orthogonality error (z)"
        );
    }

    #[test]
    fn test_svd3_f32_simple() {
        let a = Mat3F32::from_diagonal(Vec3F32::new(3.0, 2.0, 1.0));
        let svd = svd3_f32(&a);
        verify_svd_properties_f32(&a, &svd, TEST_EPSILON_F32);
    }

    #[test]
    fn test_svd3_f32_zero() {
        let a = Mat3F32::from_cols(Vec3F32::ZERO, Vec3F32::ZERO, Vec3F32::ZERO);
        let svd_result = svd3_f32(&a);
        verify_svd_properties_f32(&a, &svd_result, TEST_EPSILON_F32_STRICT);
        let s_x = svd_result.s().x_axis();
        assert!(s_x.x.abs() < TEST_EPSILON_F32_STRICT);
    }

    #[test]
    fn test_svd3_f32_identity() {
        let a = Mat3F32::IDENTITY;
        let svd_result = svd3_f32(&a);
        verify_svd_properties_f32(&a, &svd_result, TEST_EPSILON_F32_STRICT);
    }

    #[test]
    fn test_svd3_f32_rotation_matrix() {
        let cos = std::f32::consts::FRAC_PI_4.cos();
        let sin = std::f32::consts::FRAC_PI_4.sin();
        let a = Mat3F32::from_cols(
            Vec3F32::new(cos, 0.0, sin),
            Vec3F32::new(0.0, 1.0, 0.0),
            Vec3F32::new(-sin, 0.0, cos),
        );
        let svd_result = svd3_f32(&a);
        verify_svd_properties_f32(&a, &svd_result, TEST_EPSILON_F32_STRICT);
    }

    fn reference_singular_values_f32(a: &Mat3F32) -> [f32; 3] {
        let m = nalgebra::Matrix3::<f64>::from_fn(|r, c| a.col(c)[r] as f64);
        let mut s: Vec<f64> = m.singular_values().iter().copied().collect();
        s.sort_by(|x, y| y.total_cmp(x));
        [s[0] as f32, s[1] as f32, s[2] as f32]
    }

    fn assert_s_matches_reference_f32(a: &Mat3F32) {
        let svd = svd3_f32(a);
        verify_svd_properties_f32(a, &svd, TEST_EPSILON_F32);
        let s = *svd.s();
        let expected = reference_singular_values_f32(a);
        let scale = expected[0].max(1.0);
        for (c, r) in [(1, 0), (2, 0), (0, 1), (2, 1), (0, 2), (1, 2)] {
            assert!(
                s.col(c)[r].abs() <= TEST_S_OFF_DIAGONAL_F32 * scale,
                "S is not diagonal for {a:?}: {s:?}"
            );
        }
        let mut diagonal = [s.col(0)[0].abs(), s.col(1)[1].abs(), s.col(2)[2].abs()];
        diagonal.sort_by(|x, y| y.total_cmp(x));
        for (got, want) in diagonal.iter().zip(expected.iter()) {
            assert!(
                (got - want).abs() <= TEST_SINGULAR_VALUE_F32 * scale,
                "singular values {diagonal:?} do not match {expected:?} for {a:?}"
            );
        }
    }

    #[test]
    fn test_svd3_f32_s_is_diagonal() {
        let a = Mat3F32::from_cols(
            Vec3F32::new(1.0, 4.0, 7.0),
            Vec3F32::new(2.0, 5.0, 8.0),
            Vec3F32::new(3.0, 6.0, 10.0),
        );
        assert_s_matches_reference_f32(&a);
    }

    #[test]
    fn test_svd3_f32_s_is_diagonal_random() {
        let mut state: u32 = 0x1234_5678;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state as f32 / u32::MAX as f32) * 2.0 - 1.0
        };
        for _ in 0..1000 {
            let values: [f32; 9] = std::array::from_fn(|_| next());
            assert_s_matches_reference_f32(&Mat3F32::from_cols_array(&values));
        }
    }

    #[test]
    fn test_svd3_f32_s_is_diagonal_after_five_sweeps() {
        // Not converged after 4 sweeps: σ2 is then 1.56666 instead of 1.56716.
        let a = Mat3F32::from_cols_array(&[2.0, -2.0, -2.0, 2.0, -1.0, 0.0, 2.0, -1.0, 0.0]);
        assert_s_matches_reference_f32(&a);
    }

    #[test]
    fn test_svd3_f32_accuracy_is_scale_independent() {
        // A = U · diag(σ) · Vᵀ with known rotations, so the singular values are
        // known independently of the solver. Built in f64, then rounded.
        let u = Mat3F64::from_quat(QuatF64::from_xyzw(0.3, -0.5, 0.2, 0.8).normalize());
        let v = Mat3F64::from_quat(QuatF64::from_xyzw(-0.6, 0.1, 0.4, 0.7).normalize());
        for sigma in [[3.0, 2.0, 0.5], [3.0, 2.0, 0.0]] {
            let a = u * Mat3F64::from_diagonal(Vec3F64::from_array(sigma)) * v.transpose();
            for scale in [1e-37, 1e-20, 1e-6, 1e-2, 1.0, 1e3, 1e12, 1e20, 1e37] {
                let m = Mat3F32::from_cols_array(&(a * scale).to_cols_array().map(|x| x as f32));
                let svd = svd3_f32(&m);
                // S must be diagonal: reconstruction alone holds for any orthonormal V.
                let expected = Mat3F64::from_diagonal(Vec3F64::from_array(sigma)).to_cols_array();
                for (got, want) in svd.s().to_cols_array().iter().zip(expected) {
                    let err = (*got as f64 / scale - want).abs() / sigma[0];
                    assert!(err < 1e-6, "scale {scale:e}: S = {:?}", svd.s());
                }
                let usv = *svd.u() * *svd.s() * svd.v().transpose();
                for (got, want) in usv.to_cols_array().iter().zip(m.to_cols_array()) {
                    let err = (got - want).abs() as f64 / (sigma[0] * scale);
                    assert!(err < 2e-6, "scale {scale:e}: reconstruction error {err:e}");
                }
            }
        }
    }

    #[test]
    fn test_svd3_f32_resolves_small_block_next_to_large_value() {
        // The 2x2 block has singular values (0.3 ± √0.05) / 2. The second scale
        // puts it below 1e-6 of the largest value.
        for (large, block) in [(1024.0, 1.0), (1e3, 1e-3)] {
            let (a, b) = (0.1 * block, 0.2 * block);
            let m = Mat3F32::from_cols_array(&[large, 0.0, 0.0, 0.0, a, a, 0.0, a, b]);
            let s = *svd3_f32(&m).s();
            let expected = [large, 0.261_803_4 * block, 0.038_196_6 * block];
            for (i, want) in expected.into_iter().enumerate() {
                assert!((s.col(i)[i] - want).abs() < 1e-5 * want, "S = {s:?}");
            }
            assert!(s.col(2)[1].abs() < 1e-4 * block, "S = {s:?}");
        }
    }

    #[test]
    fn test_svd3_f32_v_is_a_rotation_for_tiny_columns() {
        // Two columns ~1e-12 of the first: their entries of AᵀA square to subnormals.
        let a = Mat3F32::from_cols_array(&[1e6, 0.0, 0.0, 0.0, 2e-6, 1e-6, 0.0, 1e-6, 3e-6]);
        let v = *svd3_f32(&a).v();
        let vtv = (v.transpose() * v).to_cols_array();
        for (got, want) in vtv.iter().zip(Mat3F32::IDENTITY.to_cols_array()) {
            assert!((got - want).abs() < 1e-6, "VᵀV = {vtv:?}");
        }
        assert!((v.determinant() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_svd3_f64_simple() {
        let a = Mat3F64::from_diagonal(Vec3F64::new(3.0, 2.0, 1.0));
        let svd = svd3_f64(&a);
        verify_svd_properties_f64(&a, &svd, TEST_EPSILON_F64);
    }

    #[test]
    fn test_svd3_f64_zero() {
        let a = Mat3F64::from_cols(Vec3F64::ZERO, Vec3F64::ZERO, Vec3F64::ZERO);
        let svd_result = svd3_f64(&a);
        verify_svd_properties_f64(&a, &svd_result, TEST_EPSILON_F64);
        let s_x = svd_result.s().x_axis();
        assert!(s_x.x.abs() < TEST_EPSILON_F64);
    }

    #[test]
    fn test_svd3_f64_identity() {
        let a = Mat3F64::IDENTITY;
        let svd_result = svd3_f64(&a);
        verify_svd_properties_f64(&a, &svd_result, TEST_EPSILON_F64);
    }

    #[test]
    fn test_svd3_f64_random_rotation() {
        // Test with a known rotation matrix (should have singular values 1,1,1)
        let ang = std::f64::consts::PI / 4.0;
        let cos = ang.cos();
        let sin = ang.sin();
        let a = Mat3F64::from_cols(
            Vec3F64::new(cos, sin, 0.0),
            Vec3F64::new(-sin, cos, 0.0),
            Vec3F64::new(0.0, 0.0, 1.0),
        );
        let svd = svd3_f64(&a);
        verify_svd_properties_f64(&a, &svd, TEST_EPSILON_F64);
        let s = svd.s();
        let s_vec = Vec3F64::new(s.x_axis().x, s.y_axis().y, s.z_axis().z);
        assert!((s_vec.x - 1.0).abs() < TEST_EPSILON_F64);
        assert!((s_vec.y - 1.0).abs() < TEST_EPSILON_F64);
        assert!((s_vec.z - 1.0).abs() < TEST_EPSILON_F64);
    }

    #[test]
    fn test_svd3_f64_accuracy_is_scale_independent() {
        // A = U · diag(sigma) · Vᵀ with known rotations, so the singular values
        // are known independently of the solver.
        let u = Mat3F64::from_quat(QuatF64::from_xyzw(0.3, -0.5, 0.2, 0.8).normalize());
        let v = Mat3F64::from_quat(QuatF64::from_xyzw(-0.6, 0.1, 0.4, 0.7).normalize());
        for s_ref in [[3.0, 2.0, 0.5], [3.0, 2.0, 0.0]] {
            let a = u
                * Mat3F64::from_diagonal(Vec3F64::new(s_ref[0], s_ref[1], s_ref[2]))
                * v.transpose();
            for scale in [
                1e-150, 1e-100, 1e-13, 1e-6, 1e-3, 1.0, 1e3, 1e50, 1e100, 1e150,
            ] {
                let m = a * scale;
                let svd = svd3_f64(&m);
                let diff = *svd.u() * *svd.s() * svd.v().transpose() - m;
                let err = diff.x_axis().length() + diff.y_axis().length() + diff.z_axis().length();
                let norm = m.x_axis().length() + m.y_axis().length() + m.z_axis().length();
                assert!(
                    err / norm < 1e-12,
                    "scale {scale}: relative reconstruction error {}",
                    err / norm
                );
                // Errors relative to the largest singular value, so a zero one is checked too.
                let s = svd.s();
                let got = [s.x_axis().x, s.y_axis().y, s.z_axis().z];
                for i in 0..3 {
                    let err = (got[i] / scale - s_ref[i]).abs() / s_ref[0];
                    assert!(
                        err < 1e-12,
                        "scale {scale}: singular value {i} error {err} (relative to the largest)"
                    );
                }
                // S must be diagonal: reconstruction alone holds for any orthonormal V.
                let off_diag = s.x_axis().y.abs()
                    + s.x_axis().z.abs()
                    + s.y_axis().x.abs()
                    + s.y_axis().z.abs()
                    + s.z_axis().x.abs()
                    + s.z_axis().y.abs();
                assert!(
                    off_diag / (s_ref[0] * scale) < 1e-12,
                    "scale {scale}: off-diagonal of S {off_diag}"
                );
            }
        }
    }

    #[test]
    fn test_svd3_f64_small_columns_in_each_position() {
        // Reference singular values from the roots of the Gram characteristic
        // polynomial, bisected with 90-digit decimal arithmetic.
        let cases = [
            (1e-7, [2.408_514_708_807_609e-7, 1.664_477_536_311_609_4e-7]),
            (1e-9, [2.408_514_708_807_609e-9, 1.664_477_536_311_610_8e-9]),
            (
                1e-12,
                [2.408_514_708_807_609e-12, 1.664_477_536_311_610_8e-12],
            ),
        ];
        let mut worst_relative_error = 0.0_f64;
        for (scale, expected) in cases {
            let a = Vec3F64::new(scale, 2.0 * scale, 0.0);
            let b = Vec3F64::new(2.0 * scale, -scale, scale);
            let large = Vec3F64::new(1.0, 2.0, 3.0);
            for (position, columns) in [[large, a, b], [a, large, b], [a, b, large]]
                .into_iter()
                .enumerate()
            {
                let matrix = Mat3F64::from_cols(columns[0], columns[1], columns[2]);
                let svd = svd3_f64(&matrix);
                let s = svd.s();
                let actual = [s.y_axis().y, s.z_axis().z];
                for (actual, expected) in actual.into_iter().zip(expected) {
                    let relative_error = (actual / expected - 1.0).abs();
                    assert!(relative_error.is_finite());
                    worst_relative_error = worst_relative_error.max(relative_error);
                }
                std::println!("scale {scale:e}, large column {position}: {actual:?}");
            }
        }
        assert!(
            worst_relative_error < 1e-12,
            "worst relative error in a small singular value: {worst_relative_error:e}"
        );
    }

    #[test]
    fn test_svd3_f64_subnormal_entries_stay_finite() {
        // AᵀA underflows to 0 here, so V = I and the QR step sees the
        // subnormal entries directly. Its Givens rotations must stay finite.
        let diag = Mat3F64::from_diagonal(Vec3F64::new(1e-310, 0.0, 0.0));
        let dense = Mat3F64::from_cols(
            Vec3F64::new(1e-310, -2e-310, 3e-311),
            Vec3F64::new(0.0, 4e-310, -1e-310),
            Vec3F64::new(5e-311, 0.0, 2e-310),
        );
        for m in [diag, dense] {
            let svd = svd3_f64(&m);
            for mat in [svd.u(), svd.s(), svd.v()] {
                for col in [mat.x_axis(), mat.y_axis(), mat.z_axis()] {
                    assert!(
                        col.x.is_finite() && col.y.is_finite() && col.z.is_finite(),
                        "non-finite SVD of {m:?}"
                    );
                }
            }
        }
        let svd = svd3_f64(&diag);
        assert_eq!(svd.s().x_axis().x, 1e-310);
        assert_eq!(*svd.u() * *svd.s() * svd.v().transpose(), diag);
    }

    #[test]
    fn test_svd3_f64_degenerate_essential_matrix() {
        // Essential matrix E with repeated singular values (sigma, sigma, 0)
        let e = Mat3F64::from_cols(
            Vec3F64::new(0.0, -2.552, 0.0),
            Vec3F64::new(1.708, 0.0, -8.540),
            Vec3F64::new(0.0, 8.327, 0.0),
        );
        let svd = svd3_f64(&e);

        // Verify full SVD properties: orthogonality and reconstruction
        verify_svd_properties_f64(&e, &svd, TEST_EPSILON_F64);

        let s = svd.s();
        let sigma1 = s.x_axis.x;
        let sigma2 = s.y_axis.y;
        let sigma3 = s.z_axis.z;

        let diff = (sigma1 - sigma2).abs();
        assert!(
            diff < 1e-3,
            "FAILURE: Singular values should be equal! Diff: {}",
            diff
        );
        assert!(
            sigma3.abs() < 1e-3,
            "FAILURE: Third singular value should be zero! Got: {}",
            sigma3
        );
        assert!(
            (sigma1 - 8.709).abs() < 1e-2,
            "FAILURE: Incorrect magnitude. Expected ~8.709"
        );
    }
}
