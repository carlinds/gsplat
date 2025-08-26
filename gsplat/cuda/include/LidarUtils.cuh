#pragma once

//#include "third_party/glm/glm/glm.hpp"
//#include "third_party/glm/glm/gtc/type_ptr.hpp"
#include "Common.h"
#include <cuda.h>
#include <cuda_runtime.h>

#define RAD_TO_DEG 57.2957795131f

namespace gsplat {

inline __device__ void compute_pix_velocity(
    const vec3 p_view,
    const vec3 lin_vel,
    const vec3 ang_vel,
    const vec3 vel_view,
    const float fx,
    const float fy,
    const float cx,
    const float cy,
    const uint32_t width,
    const uint32_t height,
    vec2 &total_vel_pix
) {

    float x = p_view[0], y = p_view[1], z = p_view[2];

    float tan_fovx = 0.5f * width / fx;
    float tan_fovy = 0.5f * height / fy;
    float lim_x_pos = (width - cx) / fx + 0.3f * tan_fovx;
    float lim_x_neg = cx / fx + 0.3f * tan_fovx;
    float lim_y_pos = (height - cy) / fy + 0.3f * tan_fovy;
    float lim_y_neg = cy / fy + 0.3f * tan_fovy;

    float rz = 1.f / z;
    float rz2 = rz * rz;
    float tx = z * min(lim_x_pos, max(-lim_x_neg, x * rz));
    float ty = z * min(lim_y_pos, max(-lim_y_neg, y * rz));

    // mat3x2 is 3 columns x 2 rows.
    glm::mat3x2 J = glm::mat3x2(fx * rz, 0.f,                  // 1st column
                                0.f, fy * rz,                  // 2nd column
                                -fx * tx * rz2, -fy * ty * rz2 // 3rd column
    );

    vec3 rot_part = glm::cross(ang_vel, p_view);
    vec3 total_vel = lin_vel + rot_part - vel_view;
    // negative sign: move points to the opposite direction as the camera
    total_vel_pix = -J * total_vel;
}

inline __device__ void compute_lidar_velocity(
    const vec3 p_view,
    const vec3 lin_vel,
    const vec3 ang_vel,
    const vec3 vel_view,
    mat3 &J,
    vec3 &total_vel_pix
) {
    vec3 rot_part = cross(ang_vel, p_view);
    vec3 total_vel = lin_vel + rot_part - vel_view;

    if (length(J[0]) == 0) {
        const float x2 = p_view.x * p_view.x;
        const float y2 = p_view.y * p_view.y;
        const float z2 = p_view.z * p_view.z;
        const float r2 = x2 + y2 + z2;
        const float rinv = rsqrtf(r2);
        const float sqrtx2y2 = hypotf(p_view.x, p_view.y);
        const float sqrtx2y2_inv = rhypotf(p_view.x, p_view.y);
        const float xz = p_view.x * p_view.z;
        const float yz = p_view.y * p_view.z;
        const float r2sqrtx2y2_inv = 1.f / (r2) * sqrtx2y2_inv;

        // column major, mat3x2 is 3 columns x 2 rows.
        J = mat3(
            -p_view.y / (x2 + y2) * RAD_TO_DEG, -xz * r2sqrtx2y2_inv * RAD_TO_DEG, p_view.x * rinv, // 1st column
            p_view.x / (x2 + y2) * RAD_TO_DEG,  -yz * r2sqrtx2y2_inv * RAD_TO_DEG, p_view.y * rinv,// 2nd column
            0.f                  ,                      sqrtx2y2 / r2 * RAD_TO_DEG,   p_view.z * rinv    // 3rd column
        );
    }

    // negative sign: move points to the opposite direction as the camera
    total_vel_pix = -J * total_vel;
}

inline __device__ void compute_and_sum_lidar_velocity_vjp(
    const vec3 p_view,
    const vec3 lin_vel,
    const vec3 ang_vel,
    const vec3 vel_view,
    const vec3 v_pix_velocity,
    vec3 &v_p_view_accumulator,
    vec3 &v_vel_view)
{
    vec3 rot_part = cross(ang_vel, p_view);
    vec3 total_vel = lin_vel + rot_part - vel_view;

    const float x = p_view.x;
    const float y = p_view.y;
    const float z = p_view.z;
    const float x2 = x * x;
    const float y2 = y * y;
    const float z2 = z * z;
    const float x4 = x2 * x2;
    const float y4 = y2 * y2;
    const float x2plusy2 = x2 + y2;
    const float sqrtx2y2 = hypot(x, y);
    const float sqrtx2y2_inv = rhypot(x, y);
    const float x2plusy2squared = x2plusy2 * x2plusy2;
    const float x2plusy2pow3by2 = sqrtx2y2 * x2plusy2;
    const float r2 = x2 + y2 + z2;
    const float r4 = r2 * r2;
    const float rinv = rsqrtf(r2);
    const float r3_inv = 1 / r2 * rinv;
    const float xz = x * z;
    const float xy = x * y;
    const float yz = y * z;
    const float r2sqrtx2y2_inv = 1.f / (r2) * sqrtx2y2_inv;
    const float xyz = x * y * z;
    const float denom1 = 1.f / (x2plusy2pow3by2 * r4);
    const float denom2 = 1.f / r4 * sqrtx2y2_inv;

    // column major, mat3x2 is 3 columns x 2 rows.
    mat3 J = mat3(
        -p_view.y / (x2 + y2) * RAD_TO_DEG, -xz * r2sqrtx2y2_inv * RAD_TO_DEG, p_view.x * rinv, // 1st column
        p_view.x / (x2 + y2) * RAD_TO_DEG,  -yz * r2sqrtx2y2_inv * RAD_TO_DEG, p_view.y * rinv, // 2nd column
        0.f,                                        sqrtx2y2 / r2 * RAD_TO_DEG,   p_view.z * rinv  // 3rd column
    );


    mat3 dJ_dx = mat3(
        2.f * xy / x2plusy2squared * RAD_TO_DEG , z * (2.f * x4 + x2 * y2 - y2 * (y2 + z2)) * denom1 * RAD_TO_DEG, (y2 + z2) * r3_inv,
        (y2 - x2) / x2plusy2squared * RAD_TO_DEG, xyz * (3.f * x2 + 3.f * y2 + z2) * denom1 * RAD_TO_DEG       , - xy * r3_inv,
        0.f                                            , -x * (x2 + y2 - z2) * denom2 * RAD_TO_DEG                      , - xz * r3_inv
    );

    mat3 dJ_dy = mat3(
        (y2 - x2) / x2plusy2squared * RAD_TO_DEG, xyz * (3.f * x2 + 3.f * y2 + z2) * denom1 * RAD_TO_DEG     , - xy * r3_inv,
        -2.f * xy / x2plusy2squared * RAD_TO_DEG, -z * (x4 + x2 * (z2 - y2) - 2.f * y4) * denom1 * RAD_TO_DEG, (x2 + z2) * r3_inv,
        0.f                                            , -y * (x2 + y2 - z2) * denom2 * RAD_TO_DEG                  , - yz * r3_inv
    );

    mat3 dJ_dz = mat3(
        0.f                        , -x * (x2 + y2 - z2) * denom2 * RAD_TO_DEG, - xz * r3_inv,
        0.f                        , -y * (x2 + y2 - z2) * denom2 * RAD_TO_DEG, - yz * r3_inv,
        0.f                        , -2.f * z * sqrtx2y2 / r4 * RAD_TO_DEG    , (x2 + y2) * r3_inv
    );

    v_p_view_accumulator.x -= dot(v_pix_velocity, dJ_dx * total_vel);
    v_p_view_accumulator.y -= dot(v_pix_velocity, dJ_dy * total_vel);
    v_p_view_accumulator.z -= dot(v_pix_velocity, dJ_dz * total_vel);

    vec3 v_rot_part = -transpose(J) * v_pix_velocity; // = v_total_vel

    // (v_rot_part^T * cross_prod_matrix(ang_vel))^T
    // = cross_prod_matrix(ang_vel)^T * v_rot_part // ... skew-symmetry
    // = -cross_prod_matrix(ang_vel) * v_rot_part
    // = -cross(ang_vel, v_rot_part)
    vec3 v_p_view_rot = -cross(ang_vel, v_rot_part);

    v_p_view_accumulator.x += v_p_view_rot[0];
    v_p_view_accumulator.y += v_p_view_rot[1];
    v_p_view_accumulator.z += v_p_view_rot[2];

    v_vel_view -= v_rot_part;
}

inline __device__ void depth_compensation_from_cov3d(const mat3 cov3d, const float eps2d, vec2 &depth_compensation) {
    // cov3d is a 3x3 matrix [a1, a2, a3; b1, b2, b3; c1, c2, c3]
    // but mat3 is column major
    // depth_compensation is a 2x1 vector [dc1; dc2]
    // in rowmajor terms: [invcov3d[2,0]/invcov3d[2,2]; invcov3d[2,1]/invcov3d[2,2]]
    // we can compute this by inverting the 3x3 matrix and taking the 3rd column
    // hence, we don't have to compute the full inverse
    float a1 = cov3d[0][0] + eps2d;
    float a2 = cov3d[1][0];
    float b1 = cov3d[0][1];
    float b2 = cov3d[1][1] + eps2d;
    float c1 = cov3d[0][2];
    float c2 = cov3d[1][2];

    float invD = 1/(a1*b2-a2*b1);
    depth_compensation = vec2(
        (b1*c2-b2*c1) * invD,
        (a2*c1-a1*c2) * invD
    );
}

inline __device__ void depth_compensation_from_cov3d_vjp(const mat3 cov3d, const float eps2d, const vec2 v_depth_compensation, mat3 &v_cov3d) {
    float a1 = cov3d[0][0] + eps2d;
    float a2 = cov3d[1][0];
    float b1 = cov3d[0][1];
    float b2 = cov3d[1][1] + eps2d;
    float c1 = cov3d[0][2];
    float c2 = cov3d[1][2];

    float invD = 1/(a1*b2-a2*b1);

    float dc1 = (b1*c2-b2*c1) * invD;
    float dc2 = (a2*c1-a1*c2) * invD;

    v_cov3d[0][0] += (v_depth_compensation[0] * (-dc1*b2) + v_depth_compensation[1] * (-c2-dc2*b2))*invD;
    v_cov3d[1][0] += (v_depth_compensation[0] * (dc1*b1) + v_depth_compensation[1] * (c1+dc2*b1))*invD;
    //v_cov3d[2][0] += 0.f;
    v_cov3d[0][1] += (v_depth_compensation[0] * (c2 + dc1*a2) + v_depth_compensation[1] * (dc2*a2))*invD;
    v_cov3d[1][1] += (v_depth_compensation[0] * (-c1 - dc1*a1) + v_depth_compensation[1] * (-dc2*a1))*invD;
    //v_cov3d[2][1] += 0.f;
    v_cov3d[0][2] += (v_depth_compensation[0] * (-b2) + v_depth_compensation[1] * (a2))*invD;
    v_cov3d[1][2] += (v_depth_compensation[0] * (b1) + v_depth_compensation[1] * (-a1))*invD;
    //v_cov3d[2][2] += 0.f;
}

inline __device__ void lidar_proj(
    const vec3& __restrict__ mean3d,
    const mat3& __restrict__ cov3d,
    const float eps2d,
    vec2 &mean2d,
    mat2 &cov2d,
    vec2 &depth_compensation,
    mat3 &jacobian
) {
    const float x2 = mean3d.x * mean3d.x;
    const float y2 = mean3d.y * mean3d.y;
    const float z2 = mean3d.z * mean3d.z;
    const float xz = mean3d.x * mean3d.z;
    const float yz = mean3d.y * mean3d.z;
    const float r2 = x2 + y2 + z2;
    const float rinv = rnorm3df(mean3d.x, mean3d.y, mean3d.z);
    const float sqrtx2y2 = hypotf(mean3d.x, mean3d.y);
    const float sqrtx2y2_inv = rhypotf(mean3d.x, mean3d.y);
    const float r2sqrtx2y2_inv = 1.f / (r2) * sqrtx2y2_inv;
    // column major
    // we only care about the top 2x2 submatrix
    jacobian = mat3(
        -mean3d.y / (x2 + y2) * RAD_TO_DEG, -xz * r2sqrtx2y2_inv * RAD_TO_DEG, mean3d.x * rinv, // 1st column
        mean3d.x / (x2 + y2)  * RAD_TO_DEG, -yz * r2sqrtx2y2_inv * RAD_TO_DEG, mean3d.y * rinv, // 2nd column
        0.f                               , sqrtx2y2 / r2  * RAD_TO_DEG      , mean3d.z * rinv  // 3rd column
    );

    mat3 cov3d_spherical = jacobian * cov3d * transpose(jacobian);

    cov2d = mat2(cov3d_spherical[0][0], cov3d_spherical[0][1],
                      cov3d_spherical[1][0], cov3d_spherical[1][1]);

    mean2d = vec2(
        glm::atan(mean3d.y, mean3d.x) * RAD_TO_DEG, glm::asin(mean3d.z * rinv) * RAD_TO_DEG
    );

    depth_compensation_from_cov3d(cov3d_spherical, eps2d, depth_compensation);
}

inline __device__ void lidar_proj_vjp(
    // fwd inputs
    const vec3 mean3d, const mat3 cov3d, const float eps2d,
    // grad outputs
    const vec2 v_mean2d, const mat2 v_cov2d, const vec2 v_depth_compensation,
    // grad inputs
    vec3 &v_mean3d, mat3 &v_cov3d) {

    const float x2 = mean3d.x * mean3d.x;
    const float y2 = mean3d.y * mean3d.y;
    const float z2 = mean3d.z * mean3d.z;
    const float r2 = x2 + y2 + z2;
    const float rinv = rnorm3df(mean3d.x, mean3d.y, mean3d.z);
    const float sqrtx2y2 = hypotf(mean3d.x, mean3d.y);
    const float sqrtx2y2_inv = rhypotf(mean3d.x, mean3d.y);
    const float xy = mean3d.x * mean3d.y;
    const float xz = mean3d.x * mean3d.z;
    const float yz = mean3d.y * mean3d.z;
    const float r2sqrtx2y2_inv = 1 / (r2) * sqrtx2y2_inv;

    // column major, mat3x2 is 3 columns x 2 rows.
    mat3x2 J = mat3x2(
        -mean3d.y / (x2 + y2), -xz * r2sqrtx2y2_inv, // 1st column
        mean3d.x / (x2 + y2) , -yz * r2sqrtx2y2_inv, // 2nd column
        0.f                  , sqrtx2y2 / r2     // 3rd column
    ) * RAD_TO_DEG;

    mat3 J3x3 = mat3(
        J[0][0], J[0][1], mean3d.x * rinv,
        J[1][0], J[1][1], mean3d.y * rinv,
        J[2][0], J[2][1], mean3d.z * rinv
    );

    mat3 cov3d_spherical = J3x3 * cov3d * transpose(J3x3);
    mat3 v_cov3d_spherical(0.f);
    depth_compensation_from_cov3d_vjp(cov3d_spherical, eps2d, v_depth_compensation, v_cov3d_spherical);
    v_cov3d += transpose(J3x3) * v_cov3d_spherical * J3x3;

    // cov = J * V * Jt; G = df/dcov = v_cov
    // -> df/dV = Jt * G * J
    // -> df/dJ = G * J * Vt + Gt * J * V
    v_cov3d += transpose(J) * v_cov2d * J;

    v_mean3d += v_mean2d * J;
    // vec3(
    //     -mean3d.y/(x2y2)*v_mean2d.x - mean3d.x*mean3d.z/r2sqrtx2y2*v_mean2d.y,
    //     mean3d.x/x2y2 * v_mean2d.x - mean3d.y*mean3d.z/r2sqrtx2y2*v_mean2d.y,
    //     sqrtx2y2/r2*v_mean2d.y
    // );

    const float x2plusy2 = x2 + y2;
    const float x2plusy2squared = x2plusy2 * x2plusy2;
    const float x2plusy2sqrt3andahalf = sqrtx2y2 * x2plusy2;
    const float x4 = x2 * x2;
    const float y4 = y2 * y2;
    const float r4 = r2 * r2;
    const float xyz = mean3d.x * mean3d.y * mean3d.z;
    const float denom1 = 1.f / (x2plusy2sqrt3andahalf * r4);
    const float denom2 = 1.f / r4 * sqrtx2y2_inv;
    const float r3_inv = 1.f / r2 * rinv;

    mat3x2 v_J =
        v_cov2d * J * transpose(cov3d) + transpose(v_cov2d) * J * cov3d;

    mat3 v_J3x3 = v_cov3d_spherical * J3x3 * transpose(cov3d) + transpose(v_cov3d_spherical) * J3x3 * cov3d;
    v_mean3d.x += (
        2.f * mean3d.x * mean3d.y / x2plusy2squared * (v_J[0][0] + v_J3x3[0][0])
        + (y2 - x2) / x2plusy2squared * (v_J[1][0] + v_J3x3[1][0])
        + 0.f * (v_J[2][0] + v_J3x3[2][0])
        + mean3d.z * (2.f*x4 + x2*y2 - y2*(y2 + z2)) * denom1 * (v_J[0][1] + v_J3x3[0][1])
        + xyz * (3.f*x2 + 3.f*y2 + z2) * denom1 * (v_J[1][1] + v_J3x3[1][1])
        - mean3d.x * (x2 + y2 - z2) * denom2 * (v_J[2][1]+v_J3x3[2][1])
        ) * RAD_TO_DEG;
        v_mean3d.x += (
            (y2 + z2) * r3_inv * v_J3x3[0][2] 
            - xy * r3_inv * v_J3x3[1][2] 
            - xz * r3_inv * v_J3x3[2][2]);

    v_mean3d.y += (
        (y2 - x2) / x2plusy2squared * (v_J[0][0] + v_J3x3[0][0])
        - 2.f * mean3d.x * mean3d.y / x2plusy2squared * (v_J[1][0] + v_J3x3[1][0])
        + 0.f * (v_J[2][0] + v_J3x3[2][0])
        + xyz * (3.f*x2 + 3.f*y2 + z2) * denom1 * (v_J[0][1] + v_J3x3[0][1])
        - mean3d.z * (x4 + x2*(z2-y2)-2.f*y4) * denom1 * (v_J[1][1] + v_J3x3[1][1])
        - mean3d.y * (x2 + y2 - z2) * denom2 * (v_J[2][1] + v_J3x3[2][1])
        ) * RAD_TO_DEG;
    v_mean3d.y += (
        - xy * r3_inv * v_J3x3[0][2]
        + (x2 + z2) * r3_inv * v_J3x3[1][2] 
        - yz * r3_inv * v_J3x3[2][2]
    );

    v_mean3d.z += (
        0.f * (v_J[0][0] + v_J3x3[0][0])
        + 0.f * (v_J[1][0] + v_J3x3[1][0])
        + 0.f * (v_J[2][0] + v_J3x3[2][0])
        - mean3d.x * (x2 + y2 -z2) * denom2 * (v_J[0][1] + v_J3x3[0][1])
        - mean3d.y * (x2 + y2 -z2) * denom2 * (v_J[1][1] + v_J3x3[1][1])
        - 2.f*mean3d.z * sqrtx2y2 / r4 * (v_J[2][1] + v_J3x3[2][1])
        ) * RAD_TO_DEG;
    v_mean3d.z += (
        - xz * r3_inv * v_J3x3[0][2]
        - yz * r3_inv * v_J3x3[1][2]
        + (x2 + y2) * r3_inv * v_J3x3[2][2]
    );

}

inline __device__ void vel_world_to_cam(
    // [R] is the world-to-camera rotation
    const mat3 R, const vec3 vel, vec3 &vel_c) {
    vel_c = R * vel;
}

inline __device__ void vel_world_to_cam_vjp(
    // fwd inputs
    const mat3 R, const vec3 vel,
    // grad outputs
    const vec3 v_vel_c,
    // grad inputs
    mat3 &v_R, vec3 &v_vel) {
    // for D = W * X, G = df/dD
    // df/dW = G * XT, df/dX = WT * G
    v_R += outerProduct(v_vel_c, vel);
    v_vel += transpose(R) * v_vel_c;
}

inline __device__ void pos_world_to_cam(
    // [R, t] is the world-to-camera transformation
    const mat3 R, const vec3 t, const vec3 p, vec3 &p_c) {
    p_c = R * p + t;
}

inline __device__ void pos_world_to_cam_vjp(
    // fwd inputs
    const mat3 R, const vec3 t, const vec3 p,
    // grad outputs
    const vec3 v_p_c,
    // grad inputs
    mat3 &v_R, vec3 &v_t, vec3 &v_p) {
    // for D = W * X, G = df/dD
    // df/dW = G * XT, df/dX = WT * G
    v_R += outerProduct(v_p_c, p);
    v_t += v_p_c;
    v_p += transpose(R) * v_p_c;
}

inline __device__ void covar_world_to_cam(
    // [R, t] is the world-to-camera transformation
    const mat3 R, const mat3 covar, mat3 &covar_c) {
    covar_c = R * covar * transpose(R);
}

inline __device__ void covar_world_to_cam_vjp(
    // fwd inputs
    const mat3 R, const mat3 covar,
    // grad outputs
    const mat3 v_covar_c,
    // grad inputs
    mat3 &v_R, mat3 &v_covar) {
    // for D = W * X * WT, G = df/dD
    // df/dX = WT * G * W
    // df/dW
    // = G * (X * WT)T + ((W * X)T * G)T
    // = G * W * XT + (XT * WT * G)T
    // = G * W * XT + GT * W * X
    v_R +=
        v_covar_c * R * transpose(covar) + transpose(v_covar_c) * R * covar;
    v_covar += transpose(R) * v_covar_c * R;
}

inline __device__ float inverse(const mat2 M, mat2 &Minv) {
    float det = M[0][0] * M[1][1] - M[0][1] * M[1][0];
    if (det <= 0.f) {
        return det;
    }
    float invDet = 1.f / det;
    Minv[0][0] = M[1][1] * invDet;
    Minv[0][1] = -M[0][1] * invDet;
    Minv[1][0] = Minv[0][1];
    Minv[1][1] = M[0][0] * invDet;
    return det;
}

inline __device__ float angle_difference(const float angle1, const float angle2) {
    float diff = fmodf((angle1 - angle2 + 180.f), 360.f) - 180.f;
    return diff < -180.f ? diff + 360.f : diff;
}

} // namespace gsplat