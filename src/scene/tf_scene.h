#ifndef TF_SCENE_H
#define TF_SCENE_H

#include "core/tf_math.h"
#include "core/tf_mem.h"

#include <stdint.h>

typedef struct tf_scene_vertex {
    tf_vec3 position;
    tf_vec3 normal;
    tf_vec2 uv;
} tf_scene_vertex;

typedef struct tf_scene_sphere_desc {
    float radius;
    uint32_t longitude_segments;
    uint32_t latitude_segments;
} tf_scene_sphere_desc;

typedef struct tf_scene {
    const tf_allocator* alloc;
    tf_scene_vertex* vertices;
    uint32_t* indices;
    uint32_t vertex_count;
    uint32_t index_count;
} tf_scene;

tf_result tf_scene_init(tf_scene* scene);
TF_NODISCARD tf_result tf_scene_create_uv_sphere(tf_scene* scene, const tf_scene_sphere_desc* desc);
void tf_scene_shutdown(tf_scene* scene);

#endif /* TF_SCENE_H */
