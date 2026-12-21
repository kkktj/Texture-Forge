#include "core/tf_file.h"
#include "core/tf_hash.h"
#include "core/tf_job.h"
#include "core/tf_math.h"
#include "core/tf_mem.h"
#include "core/tf_result.h"
#include "core/tf_str.h"
#include "scene/tf_scene.h"
#include "utest.h"

#include <math.h>
#include <stdatomic.h>
#include <string.h>

TF_ARRAY_DECLARE(test_u32_vec, uint32_t)
TF_MAP_DECLARE(test_u64_map, uint32_t)

UTEST(core, result_and_error_state) {
    tf_result_clear_error();
    ASSERT_STREQ(tf_result_name(TF_OK), "TF_OK");
    ASSERT_STREQ(tf_result_name(TF_ERR_SHADER_REFLECT), "TF_ERR_SHADER_REFLECT");

    tf_result_set_error(TF_ERR_IO, "testfile.c", 42, "disk %s", "full");
    const char* msg = tf_result_last_msg();
    ASSERT_TRUE(strstr(msg, "TF_ERR_IO") != NULL);
    ASSERT_TRUE(strstr(msg, "disk full") != NULL);
    tf_result_clear_error();
}

UTEST(core, checked_overflow_arithmetic) {
    size_t out = 0u;
    ASSERT_EQ(tf_add_overflow_sz(100u, 200u, &out), TF_OK);
    ASSERT_EQ(out, (size_t)300u);
    ASSERT_EQ(tf_add_overflow_sz(SIZE_MAX, 1u, &out), TF_ERR_OVERFLOW);

    ASSERT_EQ(tf_mul_overflow_sz(4096u, 4096u * 8u, &out), TF_OK);
    ASSERT_EQ(out, (size_t)(4096ULL * 4096ULL * 8ULL));
    ASSERT_EQ(tf_mul_overflow_sz((SIZE_MAX / 2u) + 1u, 2u, &out), TF_ERR_OVERFLOW);

    ASSERT_EQ(tf_align_up_sz(19u, 16u, &out), TF_OK);
    ASSERT_EQ(out, (size_t)32u);
    ASSERT_EQ(tf_align_up_sz(10u, 3u, &out), TF_ERR_INVALID_ARG);
}

UTEST(scene, configurable_uv_sphere_mesh) {
    tf_scene scene = {0};
    ASSERT_EQ(tf_scene_init(&scene), TF_OK);

    const tf_scene_sphere_desc desc = {
        .radius = 2.0f,
        .longitude_segments = 16u,
        .latitude_segments = 8u,
    };
    ASSERT_EQ(tf_scene_create_uv_sphere(&scene, &desc), TF_OK);
    ASSERT_EQ(scene.vertex_count, 121u);
    ASSERT_EQ(scene.index_count, 672u);
    ASSERT_NEAR(scene.vertices[0].position.y, 2.0f, 1.0e-6f);
    ASSERT_NEAR(scene.vertices[0].normal.y, 1.0f, 1.0e-6f);

    for (uint32_t i = 0u; i < scene.index_count; ++i) {
        ASSERT_TRUE(scene.indices[i] < scene.vertex_count);
    }
    for (uint32_t i = 0u; i < scene.vertex_count; ++i) {
        const tf_vec3 normal = scene.vertices[i].normal;
        const float len_sq = (normal.x * normal.x) + (normal.y * normal.y) + (normal.z * normal.z);
        ASSERT_NEAR(len_sq, 1.0f, 1.0e-5f);
    }

    const tf_scene_sphere_desc invalid = {
        .radius = 1.0f,
        .longitude_segments = 2u,
        .latitude_segments = 8u,
    };
    ASSERT_EQ(tf_scene_create_uv_sphere(&scene, &invalid), TF_ERR_INVALID_ARG);
    ASSERT_EQ(scene.vertex_count, 121u);
    ASSERT_EQ(scene.index_count, 672u);

    tf_scene_shutdown(&scene);
    ASSERT_TRUE(scene.vertices == NULL && scene.indices == NULL);
}

UTEST(core, allocators_arena_pool_freelist) {
    const size_t base_live = tf_mem_live_allocation_count();
    const tf_allocator* heap = tf_mem_default_allocator();

    /* 1. Linear & scratch arena */
    tf_arena arena = {0};
    ASSERT_EQ(tf_arena_init(&arena, heap, 4096u), TF_OK);
    void* p0 = tf_arena_alloc(&arena, 64u, 16u);
    ASSERT_TRUE(p0 != NULL);
    ASSERT_EQ(((uintptr_t)p0) % 16u, (uintptr_t)0u);

    const tf_arena_mark mark = tf_arena_save(&arena);
    void* p1 = tf_arena_alloc(&arena, 512u, 64u);
    ASSERT_TRUE(p1 != NULL);
    ASSERT_EQ(((uintptr_t)p1) % 64u, (uintptr_t)0u);
    tf_arena_restore(&arena, mark);
    ASSERT_EQ(arena.offset, mark);
    ASSERT_TRUE(tf_arena_alloc(&arena, 8192u, 16u) == NULL);
    tf_arena_destroy(&arena);

    /* 2. Fixed-size pool */
    tf_pool pool = {0};
    ASSERT_EQ(tf_pool_init(&pool, heap, 32u, 4u), TF_OK);
    void* slots[4] = {0};
    for (int i = 0; i < 4; ++i) {
        slots[i] = tf_pool_alloc(&pool);
        ASSERT_TRUE(slots[i] != NULL);
    }
    ASSERT_TRUE(tf_pool_alloc(&pool) == NULL);
    tf_pool_free(&pool, slots[2]);
    ASSERT_TRUE(tf_pool_alloc(&pool) != NULL);
    tf_pool_destroy(&pool);

    /* 3. Coalescing free-list allocator */
    tf_freelist fl = {0};
    ASSERT_EQ(tf_freelist_init(&fl, heap, 8192u), TF_OK);
    void* a = tf_freelist_alloc(&fl, 1024u, 16u);
    void* b = tf_freelist_alloc(&fl, 1024u, 16u);
    void* c = tf_freelist_alloc(&fl, 1024u, 16u);
    ASSERT_TRUE(a != NULL && b != NULL && c != NULL);
    tf_freelist_free(&fl, b);
    tf_freelist_free(&fl, a);
    tf_freelist_free(&fl, c);
    ASSERT_EQ(fl.used_bytes, (size_t)0u);
    /* Adjacent blocks must have coalesced back to allow a large contiguous block */
    void* big = tf_freelist_alloc(&fl, 4096u, 16u);
    ASSERT_TRUE(big != NULL);
    tf_freelist_free(&fl, big);
    tf_freelist_destroy(&fl);

    ASSERT_EQ(tf_mem_live_allocation_count(), base_live);
}

UTEST(core, containers_str_array_map) {
    const tf_allocator* heap = tf_mem_default_allocator();
    tf_str s = {0};
    ASSERT_EQ(tf_str_init(&s, heap, 16u), TF_OK);
    ASSERT_EQ(tf_str_assign(&s, tf_sv_from_cstr("Texture")), TF_OK);
    ASSERT_EQ(tf_str_append(&s, tf_sv_from_cstr("Forge")), TF_OK);
    ASSERT_TRUE(tf_sv_eq(tf_str_as_view(&s), tf_sv_from_cstr("TextureForge")));
    ASSERT_EQ(tf_str_format(&s, "v%d.%d", 0, 1), TF_OK);
    ASSERT_STREQ(s.ptr, "v0.1");
    tf_str_destroy(&s);

    test_u32_vec vec;
    test_u32_vec_init(&vec, heap);
    for (uint32_t i = 0u; i < 64u; ++i) {
        ASSERT_EQ(test_u32_vec_push(&vec, i * 3u), TF_OK);
    }
    ASSERT_EQ(vec.len, (size_t)64u);
    ASSERT_EQ(*test_u32_vec_at(&vec, 10u), 30u);
    test_u32_vec_destroy(&vec);

    test_u64_map map;
    test_u64_map_init(&map, heap);
    for (uint64_t k = 1u; k <= 100u; ++k) {
        ASSERT_EQ(test_u64_map_put(&map, k * 1337ULL, (uint32_t)k), TF_OK);
    }
    uint32_t* found = test_u64_map_get(&map, 55ULL * 1337ULL);
    ASSERT_TRUE(found != NULL && *found == 55u);
    ASSERT_TRUE(test_u64_map_get(&map, 999999ULL) == NULL);
    test_u64_map_destroy(&map);
}

UTEST(core, deterministic_hash_and_crc32) {
    const uint32_t h0 = tf_pcg_hash2d(10u, 20u, 42u);
    const uint32_t h1 = tf_pcg_hash2d(10u, 20u, 42u);
    const uint32_t h2 = tf_pcg_hash2d(11u, 20u, 42u);
    ASSERT_EQ(h0, h1);
    ASSERT_NE(h0, h2);

    const float u = tf_hash_to_unorm(h0);
    ASSERT_TRUE(u >= 0.0f && u < 1.0f);

    const char* check = "123456789";
    ASSERT_EQ(tf_crc32_ieee(check, 9u), 0xCBF43926u);
    ASSERT_NE(tf_hash_fnv1a64(check, 9u), (uint64_t)0u);
}

UTEST(core, simd_math_row_major_and_dispatch) {
    const tf_mat4 tr = tf_mat4_translate((tf_vec3){2.0f, -3.0f, 5.0f});
    const tf_vec4 p = tf_mat4_mul_vec4(&tr, (tf_vec4){1.0f, 2.0f, 3.0f, 1.0f});
    ASSERT_NEAR(p.x, 3.0f, 1e-5f);
    ASSERT_NEAR(p.y, -1.0f, 1e-5f);
    ASSERT_NEAR(p.z, 8.0f, 1e-5f);
    ASSERT_NEAR(p.w, 1.0f, 1e-5f);

    float src[37];
    float out_sse[37];
    float out_avx[37];
    float out_disp[37];
    for (size_t i = 0u; i < 37u; ++i) {
        src[i] = (float)i * 0.25f - 4.0f;
    }

    tf_math_scale_bias_f32_sse41(out_sse, src, 37u, 1.75f, -0.5f);
    tf_math_scale_bias_f32(out_disp, src, 37u, 1.75f, -0.5f);
    for (size_t i = 0u; i < 37u; ++i) {
        ASSERT_NEAR(out_sse[i], src[i] * 1.75f - 0.5f, 1e-5f);
        ASSERT_NEAR(out_disp[i], out_sse[i], 1e-5f);
    }

    if (tf_math_has_avx2()) {
        tf_math_scale_bias_f32_avx2(out_avx, src, 37u, 1.75f, -0.5f);
        for (size_t i = 0u; i < 37u; ++i) {
            ASSERT_NEAR(out_avx[i], out_sse[i], 1e-5f);
        }
    }
}

typedef struct test_job_ctx {
    atomic_uint* sum;
    uint32_t value;
} test_job_ctx;

static void test_job_worker(void* user_data, uint32_t worker_index) {
    (void)worker_index;
    const test_job_ctx* ctx = (const test_job_ctx*)user_data;
    atomic_fetch_add_explicit(ctx->sum, ctx->value, memory_order_relaxed);
}

UTEST(core, mpmc_job_system_executes_all_jobs) {
    tf_job_sys* sys = NULL;
    ASSERT_EQ(tf_job_sys_create(tf_mem_default_allocator(), 4u, 512u, &sys), TF_OK);

    atomic_uint sum = 0u;
    tf_job_counter counter;
    tf_job_counter_init(&counter, 256u);

    test_job_ctx ctx = {.sum = &sum, .value = 1u};
    for (uint32_t i = 0u; i < 256u; ++i) {
        const tf_job_desc jd = {
            .fn = test_job_worker,
            .user_data = &ctx,
            .counter = &counter,
        };
        ASSERT_EQ(tf_job_submit(sys, &jd), TF_OK);
    }

    tf_job_wait(sys, &counter);
    ASSERT_EQ(atomic_load(&sum), 256u);
    tf_job_sys_destroy(sys);
}

UTEST(core, allocators_realloc_alignment_shrink_and_arena_bounds) {
    const size_t base_live = tf_mem_live_allocation_count();
    const tf_allocator* heap = tf_mem_default_allocator();

    /* Aligned 64-byte alloc grown with default realloc (must preserve alignment & copy cleanly) */
    uint8_t* p = (uint8_t*)TF_ALLOC_ALIGNED(heap, 64u, 64u);
    ASSERT_TRUE(p != NULL);
    ASSERT_EQ(((uintptr_t)p) % 64u, (uintptr_t)0u);
    for (uint8_t i = 0u; i < 64u; ++i) {
        p[i] = (uint8_t)(i ^ 0xA5u);
    }

    p = (uint8_t*)TF_REALLOC(heap, p, 256u);
    ASSERT_TRUE(p != NULL);
    ASSERT_EQ(((uintptr_t)p) % 64u, (uintptr_t)0u);
    for (uint8_t i = 0u; i < 64u; ++i) {
        ASSERT_EQ(p[i], (uint8_t)(i ^ 0xA5u));
    }

    /* Realloc to 0 must free cleanly and leave zero tracked allocations */
    p = (uint8_t*)TF_REALLOC(heap, p, 0u);
    ASSERT_TRUE(p == NULL);
    ASSERT_EQ(tf_mem_live_allocation_count(), base_live);

    /* Growing dynamic tf_str inside tight tf_arena must never over-read past old offset */
    tf_arena arena = {0};
    ASSERT_EQ(tf_arena_init(&arena, heap, 512u), TF_OK);
    const tf_allocator* arena_alloc = tf_arena_as_allocator(&arena);
    tf_str a_str = {0};
    ASSERT_EQ(tf_str_init(&a_str, arena_alloc, 16u), TF_OK);
    ASSERT_EQ(tf_str_assign(&a_str, tf_sv_from_cstr("0123456789ABCDEF")), TF_OK);
    ASSERT_EQ(tf_str_append(&a_str, tf_sv_from_cstr("_extended_payload_under_asan_check")), TF_OK);
    ASSERT_STREQ(a_str.ptr, "0123456789ABCDEF_extended_payload_under_asan_check");
    tf_arena_destroy(&arena);

    /* Free-list realloc + shrink-to-0 must leave zero used bytes */
    tf_freelist fl = {0};
    ASSERT_EQ(tf_freelist_init(&fl, heap, 4096u), TF_OK);
    const tf_allocator* fl_alloc = tf_freelist_as_allocator(&fl);
    uint8_t* f = (uint8_t*)TF_ALLOC_ALIGNED(fl_alloc, 128u, 32u);
    ASSERT_TRUE(f != NULL);
    ASSERT_EQ(((uintptr_t)f) % 32u, (uintptr_t)0u);
    f[0] = 0x5Au;
    f[127] = 0xC3u;
    f = (uint8_t*)TF_REALLOC(fl_alloc, f, 512u);
    ASSERT_TRUE(f != NULL);
    ASSERT_EQ(f[0], (uint8_t)0x5Au);
    ASSERT_EQ(f[127], (uint8_t)0xC3u);
    f = (uint8_t*)TF_REALLOC(fl_alloc, f, 0u);
    ASSERT_TRUE(f == NULL);
    ASSERT_EQ(fl.used_bytes, (size_t)0u);
    tf_freelist_destroy(&fl);

    ASSERT_EQ(tf_mem_live_allocation_count(), base_live);
}
