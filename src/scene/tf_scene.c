#include "scene/tf_scene.h"

#include <float.h>
#include <math.h>
#include <string.h>

static tf_scene_vertex make_sphere_vertex(float radius, float theta, float phi, uint32_t longitude,
                                          uint32_t latitude, uint32_t longitude_segments,
                                          uint32_t latitude_segments) {
    const float sin_theta = sinf(theta);
    const float nx = sin_theta * cosf(phi);
    const float ny = cosf(theta);
    const float nz = sin_theta * sinf(phi);
    const tf_scene_vertex vertex = {
        .position = {nx * radius, ny * radius, nz * radius},
        .normal = {nx, ny, nz},
        .uv = {(float)longitude / (float)longitude_segments,
               (float)latitude / (float)latitude_segments},
    };
    return vertex;
}

tf_result tf_scene_init(tf_scene* scene) {
    if (!scene) {
        return TF_ERR_INVALID_ARG;
    }
    memset(scene, 0, sizeof(*scene));
    scene->alloc = tf_mem_default_allocator();
    return TF_OK;
}

TF_NODISCARD tf_result tf_scene_create_uv_sphere(tf_scene* scene,
                                                 const tf_scene_sphere_desc* desc) {
    if (!scene || !scene->alloc || !desc || !(desc->radius > 0.0f) || desc->radius > FLT_MAX ||
        desc->longitude_segments < 3u || desc->latitude_segments < 2u) {
        TF_FAIL(TF_ERR_INVALID_ARG,
                "UV sphere requires a scene, positive radius, and at least 3x2 segments");
    }

    size_t ring_stride = 0u;
    size_t ring_vertex_count = 0u;
    size_t vertex_count = 0u;
    size_t index_count = 0u;
    size_t vertex_bytes = 0u;
    size_t index_bytes = 0u;
    const size_t ring_count = (size_t)desc->latitude_segments - 1u;
    tf_result res = tf_add_overflow_sz((size_t)desc->longitude_segments, 1u, &ring_stride);
    if (res != TF_OK ||
        (res = tf_mul_overflow_sz(ring_count, ring_stride, &ring_vertex_count)) != TF_OK ||
        (res = tf_add_overflow_sz(ring_vertex_count, 2u, &vertex_count)) != TF_OK ||
        (res = tf_mul_overflow_sz((size_t)desc->longitude_segments, ring_count, &index_count)) !=
            TF_OK ||
        (res = tf_mul_overflow_sz(index_count, 6u, &index_count)) != TF_OK ||
        vertex_count > UINT32_MAX || index_count > UINT32_MAX ||
        (res = tf_mul_overflow_sz(vertex_count, sizeof(tf_scene_vertex), &vertex_bytes)) != TF_OK ||
        (res = tf_mul_overflow_sz(index_count, sizeof(uint32_t), &index_bytes)) != TF_OK) {
        TF_FAIL(TF_ERR_OVERFLOW, "UV sphere segment counts overflow supported mesh limits");
    }

    tf_scene_vertex* vertices = (tf_scene_vertex*)TF_ALLOC(scene->alloc, vertex_bytes);
    uint32_t* indices = (uint32_t*)TF_ALLOC(scene->alloc, index_bytes);
    if (!vertices || !indices) {
        TF_FREE(scene->alloc, vertices);
        TF_FREE(scene->alloc, indices);
        TF_FAIL(TF_ERR_OUT_OF_MEMORY, "Failed allocating UV sphere mesh buffers");
    }

    const float pi = acosf(-1.0f);
    vertices[0] = (tf_scene_vertex){
        .position = {0.0f, desc->radius, 0.0f},
        .normal = {0.0f, 1.0f, 0.0f},
        .uv = {0.5f, 0.0f},
    };
    const uint32_t ring_stride_u32 = desc->longitude_segments + 1u;
    for (uint32_t lat = 1u; lat < desc->latitude_segments; ++lat) {
        const float theta = pi * (float)lat / (float)desc->latitude_segments;
        const uint32_t ring_base = 1u + (lat - 1u) * ring_stride_u32;
        for (uint32_t lon = 0u; lon <= desc->longitude_segments; ++lon) {
            const float phi = 2.0f * pi * (float)lon / (float)desc->longitude_segments;
            vertices[ring_base + lon] =
                make_sphere_vertex(desc->radius, theta, phi, lon, lat, desc->longitude_segments,
                                   desc->latitude_segments);
        }
    }
    const uint32_t bottom_index = (uint32_t)(vertex_count - 1u);
    vertices[bottom_index] = (tf_scene_vertex){
        .position = {0.0f, -desc->radius, 0.0f},
        .normal = {0.0f, -1.0f, 0.0f},
        .uv = {0.5f, 1.0f},
    };

    size_t index_at = 0u;
    const uint32_t first_ring = 1u;
    for (uint32_t lon = 0u; lon < desc->longitude_segments; ++lon) {
        indices[index_at++] = 0u;
        indices[index_at++] = first_ring + lon + 1u;
        indices[index_at++] = first_ring + lon;
    }

    for (uint32_t lat = 0u; lat + 2u < desc->latitude_segments; ++lat) {
        const uint32_t upper = 1u + lat * ring_stride_u32;
        const uint32_t lower = upper + ring_stride_u32;
        for (uint32_t lon = 0u; lon < desc->longitude_segments; ++lon) {
            const uint32_t a = upper + lon;
            const uint32_t b = a + 1u;
            const uint32_t c = lower + lon;
            const uint32_t d = c + 1u;
            indices[index_at++] = a;
            indices[index_at++] = b;
            indices[index_at++] = c;
            indices[index_at++] = b;
            indices[index_at++] = d;
            indices[index_at++] = c;
        }
    }

    const uint32_t last_ring = 1u + (desc->latitude_segments - 2u) * ring_stride_u32;
    for (uint32_t lon = 0u; lon < desc->longitude_segments; ++lon) {
        indices[index_at++] = last_ring + lon;
        indices[index_at++] = last_ring + lon + 1u;
        indices[index_at++] = bottom_index;
    }

    TF_FREE(scene->alloc, scene->vertices);
    TF_FREE(scene->alloc, scene->indices);
    scene->vertices = vertices;
    scene->indices = indices;
    scene->vertex_count = (uint32_t)vertex_count;
    scene->index_count = (uint32_t)index_count;
    return TF_OK;
}

void tf_scene_shutdown(tf_scene* scene) {
    if (!scene) {
        return;
    }
    if (scene->alloc) {
        TF_FREE(scene->alloc, scene->vertices);
        TF_FREE(scene->alloc, scene->indices);
    }
    memset(scene, 0, sizeof(*scene));
}
