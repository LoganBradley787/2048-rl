/* 2048 bitboard engine, n-tuple network with TD(0)/TC learning, expectimax search.
 *
 * Board: 128-bit integer, cell i (row-major, 0..15) lives in bits 5i..5i+4 and
 * holds the tile exponent (0 = empty, up to 17 = 131072, the largest tile a 4x4
 * board can hold). Rules match game2048/core.py.
 *
 * Directions: 0 = up, 1 = right, 2 = down, 3 = left.
 */

#include <math.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/mman.h>
#if defined(__AVX2__) && defined(__BMI2__)
#include <immintrin.h>
#include <cpuid.h>
#define NT_SIMD 1                /* x86-64 with AVX2: the 8 symmetric samples of a pattern are indexed at once */
#endif

typedef __uint128_t board_t;
typedef uint32_t row_t;

#define CB 5                     /* bits per cell */
#define CMASK 31
#define MAX_EXP 17
#define RADIX 18                 /* table digit per cell: exponents 0..17 */
#define ROW_BITS 20
#define ROW_MASK 0xFFFFFu
#define ROW_N (1u << ROW_BITS)
#define MAX_PATTERNS 16
#define MAX_LEN 8
#define MAX_STAGES 8
#define TT_BITS 20               /* default transposition table: 2^20 entries (32 MB) per search thread */
#define TT_BITS_MAX 28

static inline int cell(board_t b, int i) { return (int)((b >> (CB * i)) & CMASK); }
static inline board_t put(int v, int i) { return (board_t)v << (CB * i); }
static inline board_t mk(uint64_t lo, uint64_t hi) { return ((board_t)hi << 64) | lo; }
static inline uint64_t lo64(board_t b) { return (uint64_t)b; }
static inline uint64_t hi64(board_t b) { return (uint64_t)(b >> 64); }
static inline uint64_t hash128(board_t b) {
    return (lo64(b) * 0x9E3779B97F4A7C15ULL) ^ (hi64(b) * 0xD1B54A32D192ED03ULL + 0x632BE59BD9B4E019ULL);
}

/* ---------------------------------------------------------------- engine --- */

typedef struct { row_t left, right; int32_t reward_l, reward_r; } rowent_t;   /* one line of cache per row */
static rowent_t *rowtab;
static int tables_ready = 0;
static pthread_mutex_t tables_lock = PTHREAD_MUTEX_INITIALIZER;

static inline row_t reverse_row(row_t r) {
    return ((r >> 15) & 0x1F) | (((r >> 10) & 0x1F) << 5) | (((r >> 5) & 0x1F) << 10) | ((r & 0x1F) << 15);
}

static void init_tables(void) {
    pthread_mutex_lock(&tables_lock);
    if (!tables_ready) {
        rowtab = (rowent_t *)malloc(sizeof(rowent_t) * ROW_N);
        for (uint32_t idx = 0; idx < ROW_N; idx++) {
            int cells[4] = {(int)(idx & CMASK), (int)((idx >> 5) & CMASK), (int)((idx >> 10) & CMASK), (int)((idx >> 15) & CMASK)};
            int tiles[4], nt = 0;
            for (int i = 0; i < 4; i++) if (cells[i]) tiles[nt++] = cells[i];
            int out[4] = {0, 0, 0, 0}, no = 0, reward = 0;
            for (int i = 0; i < nt;) {
                if (i + 1 < nt && tiles[i] == tiles[i + 1] && tiles[i] < MAX_EXP) {
                    out[no++] = tiles[i] + 1;
                    reward += 1 << (tiles[i] + 1);
                    i += 2;
                } else {
                    out[no++] = tiles[i++];
                }
            }
            row_t res = (row_t)(out[0] | (out[1] << 5) | (out[2] << 10) | (out[3] << 15));
            rowtab[idx].left = res;
            rowtab[idx].reward_l = reward;
            rowtab[reverse_row(idx)].right = reverse_row(res);
            rowtab[reverse_row(idx)].reward_r = reward;
        }
        tables_ready = 1;
    }
    pthread_mutex_unlock(&tables_lock);
}

/* With AVX2: the cells spread to bytes, the bytes turned with one shuffle, the cells packed again (bits above the
 * 16 cells kept as they are). Otherwise two rounds of masked swaps: cells 1-4, 3-6, 9-12, 11-14 (within each 2x2
 * block), then the top-right 2x2 block with the bottom-left one. The same board either way. */
static inline board_t transpose(board_t x) {
#ifdef NT_SIMD
    const uint64_t five = 0x1F1F1F1F1F1F1F1FULL;
    __m128i c = _mm_set_epi64x((long long)_pdep_u64((uint64_t)(x >> 40), five), (long long)_pdep_u64((uint64_t)x, five));
    c = _mm_shuffle_epi8(c, _mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15));
    uint64_t lo = _pext_u64((uint64_t)_mm_cvtsi128_si64(c), five), hi = _pext_u64((uint64_t)_mm_extract_epi64(c, 1), five);
    return mk(lo | hi << 40, hi >> 24 | (hi64(x) & ~0xFFFFULL));
#else
    const board_t m1 = put(CMASK, 1) | put(CMASK, 3) | put(CMASK, 9) | put(CMASK, 11);
    const board_t m2 = put(CMASK, 2) | put(CMASK, 3) | put(CMASK, 6) | put(CMASK, 7);
    board_t t = ((x >> (3 * CB)) ^ x) & m1;
    x ^= t ^ (t << (3 * CB));
    t = ((x >> (6 * CB)) ^ x) & m2;
    return x ^ t ^ (t << (6 * CB));
#endif
}

static inline board_t slide_left(board_t b, int *reward) {
    board_t r = 0;
    int s = 0;
    for (int i = 0; i < 4; i++) {
        row_t row = (row_t)((b >> (ROW_BITS * i)) & ROW_MASK);
        r |= (board_t)rowtab[row].left << (ROW_BITS * i);
        s += rowtab[row].reward_l;
    }
    *reward = s;
    return r;
}

static inline board_t slide_right(board_t b, int *reward) {
    board_t r = 0;
    int s = 0;
    for (int i = 0; i < 4; i++) {
        row_t row = (row_t)((b >> (ROW_BITS * i)) & ROW_MASK);
        r |= (board_t)rowtab[row].right << (ROW_BITS * i);
        s += rowtab[row].reward_r;
    }
    *reward = s;
    return r;
}

static inline board_t do_move(board_t b, int dir, int *reward) {
    switch (dir) {
        case 0: return transpose(slide_left(transpose(b), reward));
        case 1: return slide_right(b, reward);
        case 2: return transpose(slide_right(transpose(b), reward));
        default: return slide_left(b, reward);
    }
}

#ifdef NT_SIMD
static inline __m128i cell_bytes(board_t b) {          /* cell i in byte i */
    return _mm_set_epi64x((long long)_pdep_u64((uint64_t)(b >> 40), 0x1F1F1F1F1F1F1F1FULL),
                          (long long)_pdep_u64((uint64_t)b, 0x1F1F1F1F1F1F1F1FULL));
}

/* Bit v set when some cell holds v (bit 0: an empty cell). */
static inline uint32_t cells_present(board_t b) {
    const __m128i c = cell_bytes(b);
    const __m256i one = _mm256_set1_epi32(1);
    __m256i m = _mm256_or_si256(_mm256_sllv_epi32(one, _mm256_cvtepu8_epi32(c)),
                                _mm256_sllv_epi32(one, _mm256_cvtepu8_epi32(_mm_unpackhi_epi64(c, c))));
    __m128i x = _mm_or_si128(_mm256_castsi256_si128(m), _mm256_extracti128_si256(m, 1));
    x = _mm_or_si128(x, _mm_shuffle_epi32(x, 0x4E));
    x = _mm_or_si128(x, _mm_shuffle_epi32(x, 0xB1));
    return (uint32_t)_mm_cvtsi128_si32(x);
}

static inline int count_empty(board_t b) {
    return __builtin_popcount((unsigned)_mm_movemask_epi8(_mm_cmpeq_epi8(cell_bytes(b), _mm_setzero_si128())));
}

static inline int max_exp(board_t b) { return 31 - __builtin_clz(cells_present(b) | 1u); }
#else
static inline uint32_t cells_present(board_t b) {
    uint32_t m = 0;
    for (int i = 0; i < 16; i++) m |= 1u << cell(b, i);
    return m;
}

static inline int count_empty(board_t b) {
    int n = 0;
    for (int i = 0; i < 16; i++) n += cell(b, i) == 0;
    return n;
}

static inline int max_exp(board_t b) {
    int m = 0;
    for (int i = 0; i < 16; i++) {
        int v = cell(b, i);
        if (v > m) m = v;
    }
    return m;
}
#endif

static inline uint64_t rng_next(uint64_t *s) {  /* splitmix64 */
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline board_t spawn(board_t b, uint64_t *rng) {
#ifdef NT_SIMD
    /* the empty cells as a bit mask, and the k-th of them by depositing bit k into it */
    __m128i cells = _mm_set_epi64x((long long)_pdep_u64((uint64_t)(b >> 40), 0x1F1F1F1F1F1F1F1FULL),
                                   (long long)_pdep_u64((uint64_t)b, 0x1F1F1F1F1F1F1F1FULL));
    unsigned free_mask = (unsigned)_mm_movemask_epi8(_mm_cmpeq_epi8(cells, _mm_setzero_si128()));
    if (!free_mask) return b;
    uint64_t r0 = rng_next(rng);
    unsigned k0 = (unsigned)((r0 & 0xFFFFFFFFULL) % (uint64_t)__builtin_popcount(free_mask));
    return b | put(((r0 >> 32) % 10 == 0) ? 2 : 1, __builtin_ctz(_pdep_u32(1u << k0, free_mask)));
#else
    int empty = count_empty(b);
    if (!empty) return b;
    uint64_t r = rng_next(rng);
    int k = (int)((r & 0xFFFFFFFFULL) % (uint64_t)empty);
    int val = ((r >> 32) % 10 == 0) ? 2 : 1;
    for (int i = 0; i < 16; i++) {
        if (cell(b, i) == 0 && k-- == 0) return b | put(val, i);
    }
    return b;
#endif
}

static inline uint64_t game_seed(uint64_t seed, long g) {
    return seed * 0x9E3779B97F4A7C15ULL + (uint64_t)g * 0xD1B54A32D192ED03ULL + 0x632BE59BD9B4E019ULL;
}

/* --------------------------------------------------------------- network --- */

#define HEUR_SCHED_MAX 8

typedef struct {
    board_t key;
    double val;
    uint8_t depth;
    float prob;              /* heuristic search with a probability cutoff: the (rounded) probability searched at;
                              * fits in the padding, the entry stays 32 bytes */
} tt_entry_t;

typedef struct search_ctx {
    tt_entry_t *tt;
    int bits;                /* the table holds 2^bits entries */
    double cutoff;
    struct net *net;
    uint64_t version;
    int heur_sym;            /* sticky heuristic (net.heur 3): the orientation this game plays in, -1 = not chosen yet.
                              * A context plays one game at a time; every loop that starts a game calls ctx_new_game */
    struct hleaf *hleaf;     /* the heuristic's leaf scores (see heur_leaf), made on first use */
} search_ctx_t;

/* Stages: a board's stage is the number of boundaries its tile set has reached
 * (see board_scale); each stage owns a table set. The first `tc_stages` stages learn with temporal
 * coherence (per-entry E/A sums, 8 extra bytes per weight); the rest with plain
 * TD and one "touched" bit per entry. Promotion: an entry a stage never touched
 * reads through to the previous stage. `flags` is 0 for weights-only nets, where
 * promotion has been baked into the tables. */
typedef struct net {
    int K;
    int tc_stages;
    int flags;
    int n_stages;            /* = n_bounds + 1 */
    int n_bounds;
    int64_t bounds[MAX_STAGES];
    int len[MAX_PATTERNS];
    int orig[MAX_PATTERNS][MAX_LEN];
    int cells[MAX_PATTERNS][8][MAX_LEN];
    uint8_t shuf[MAX_PATTERNS][MAX_LEN][16];   /* shuf[k][j][s] = cells[k][s][j]: byte shuffles for the vector path */
    uint8_t quad[MAX_PATTERNS][32];            /* 6-cell patterns: cells 0-3 of symmetries 0-3, then of 4-7 */
    uint8_t pair45[MAX_PATTERNS][16];          /* ... and cells (4,5) of each symmetry, side by side */
    size_t size[MAX_PATTERNS];
    /* One table per stage and pattern. A plain stage's table is its weights. A temporal coherence stage's
     * table holds a record of four floats per entry: weight, sum of errors, sum of absolute errors, unused;
     * an update then touches one line of cache, not three. See stage_shift, ENTRY_W, ENTRY_E, ENTRY_A. */
    float *w[MAX_STAGES][MAX_PATTERNS];
    uint8_t *bits[MAX_STAGES][MAX_PATTERNS];
    uint64_t version;        /* bumped whenever weights change; search contexts flush on mismatch */
    search_ctx_t *main_ctx;  /* for single-threaded best_move calls */
    search_ctx_t *choose_ctx; /* same, for the choose-mode search (its own transposition table) */
    double leaf_snake;       /* weight of snake_score added to expectimax leaves (0 = tables only) */
    double snake_decay;      /* weight ratio between consecutive cells on the snake path */
    double snake_w[16];      /* snake_decay^k */
    int downgrade;           /* exponent of the tile that switches tile downgrading on at the search root (0 = off) */
    int endgame;             /* exact endgame tables choose the move from this many locked tiles on (0 = off) */
    int expect;              /* training target: 0 = the tile that appeared, 1 = the average over every tile that could */
    int tt_bits;             /* transposition table size for searches on this network */
    int depth_cap[17];       /* random-spawn search: deepest search for a root with this many empty cells (0 = no cap) */
    double eg_bonus;         /* root moves into an endgame table position gain eg_bonus x the table's chance (0 = off) */
    int deep_depth;          /* search at least this deep when the board holds every tile in deep_need (0 = off) */
    unsigned deep_need;      /* bit e: a tile 2^e (before the depth caps; tables still take their boards first) */
    int heur;                /* late boards (see HEUR_FROM) are searched with macroxue's heuristic, not the tables:
                              * 1 = turned per move, 2 = as given, 3 = turned once per game (see heur_best) */
    int heur_prune;          /* ... with his pruning and loss value (see heur_best) */
    int heur_depth;          /* ... at this depth instead of the game's (0 = the game's; depth caps still apply) */
    int64_t heur_from;       /* ... from boards whose tile set (board_scale) is at least this (0 = HEUR_FROM) */
    double heur_cutoff;      /* ... with this probability cutoff (0 = the search's own; see heur_chance) */
    int heur_sched_n;        /* ... tiers: from tile set heur_sched_scale[i] (ascending) on, depth heur_sched_depth[i] */
    int64_t heur_sched_scale[HEUR_SCHED_MAX];
    int heur_sched_depth[HEUR_SCHED_MAX];
    double heur_sched_cutoff[HEUR_SCHED_MAX];   /* ... and this cutoff (< 0 = heur_cutoff's) */
    int block_tier;          /* block-tier tables (nt_block_load) play boards no ladder table holds (0 = off) */
    int64_t block_from;      /* ... whose tile set (board_scale) is at least this (0 = every board) */
    float block_min[2];      /* ... a reading of shape sh (0 b6, 1 b5) plays only if its best chance is above this */
    int block_b5_first;      /* ... 1: every b5 reading before any b6 one (macroxue's order); 0: by table anchor.
                              * Without block_far the order is the same: a b5 reading's table is always above any
                              * b6 reading's (b5 needs r1c2 below its table, r1c2 >= the b6 anchor) */
    int block_far;           /* ... 1: a b6 block reads the largest table that soundly holds it (see blk_reach);
                              * 2: as 1, but only while it fits its own anchor's caps and is not at its goal */
    float block_step;        /* ... a reading whose best chance is at most this (> 0) is read in the next smaller loaded
                              * table instead (same shape and orientation, a nearer goal), while it fits the caps */
    int block_loose;         /* ... 1: a b6 block may have r0c2 below r1c2 (not equal, and at least the anchor so
                              * that r0c3, cap anchor-1, cannot merge into it): macroxue's big build's rule */
    int64_t stop_scale;      /* training: a game ends at the first afterstate whose tile set (board_scale) is at least
                              * this (0 = never), worth stop_bonus + stop_net's value of it (tile-downgraded) */
    float stop_bonus;
    const struct net *stop_net;
} net_t;

static inline size_t tt_hash(const search_ctx_t *c, board_t b) { return (size_t)(hash128(b) >> (64 - c->bits)); }
#define LEAF_BITS 12             /* leaves get a small table of their own, after the main one in the same block:
                                  * 4,096 entries stay in the core's cache and catch as many repeats as a million do */
static inline tt_entry_t *leaf_slot(const search_ctx_t *c, board_t b) {
    return c->tt + ((size_t)1 << c->bits) + (size_t)(hash128(b) >> (64 - LEAF_BITS));
}

/* Which tiles are on the board: the sum of the distinct tile values present. A
 * boundary is compared with it, so 16384 means "holds a 16384 or larger" and
 * 49152 "holds a 32768 and a 16384, or larger" (the convention of Guei et al.). */
static inline int64_t board_scale(board_t b) { return (int64_t)(cells_present(b) & ~1u); }

static inline int stage_of(board_t b, const int64_t *bounds, int n_bounds) {
    if (n_bounds == 0) return 0;
    int64_t m = board_scale(b);
    int s = 0;
    while (s < n_bounds && m >= bounds[s]) s++;
    return s;
}

int nt_stage_of(uint64_t lo, uint64_t hi, const int64_t *bounds, int n_bounds) { return stage_of(mk(lo, hi), bounds, n_bounds); }

/* The cell that symmetry s puts at `cell`: the column mirrored (s & 4), then turned a quarter (s & 3) times. */
static const uint8_t SYM_CELL[8][16] = {
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
    {12, 8, 4, 0, 13, 9, 5, 1, 14, 10, 6, 2, 15, 11, 7, 3},
    {15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0},
    {3, 7, 11, 15, 2, 6, 10, 14, 1, 5, 9, 13, 0, 4, 8, 12},
    {3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12},
    {0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15},
    {12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3},
    {15, 11, 7, 3, 14, 10, 6, 2, 13, 9, 5, 1, 12, 8, 4, 0}};

static inline int sym_cell(int cell, int s) { return SYM_CELL[s][cell]; }

/* Snake-order score: the tiles read along the path 0 1 2 3 / 7 6 5 4 / 8 9 10 11 /
 * 15 14 13 12, the k-th weighted by decay^k, best of the 8 symmetries. A chain
 * laid out as a snake scores highest; a scattered chain loses the weight of every
 * tile that is off its place. Added to the search's leaf value with a tunable
 * weight so the chain stays in a shape that can be collapsed. The decay belongs to
 * the network (0.5 by default: the head dominates; nearer 1 the whole chain's
 * order counts). */
#define SNAKE_DECAY_DEFAULT 0.5
static const int SNAKE_PATH[16] = {0, 1, 2, 3, 7, 6, 5, 4, 8, 9, 10, 11, 15, 14, 13, 12};
static int snake_cells[8][16];
static pthread_once_t snake_once = PTHREAD_ONCE_INIT;

static void snake_init(void) {
    for (int sym = 0; sym < 8; sym++)
        for (int k = 0; k < 16; k++) snake_cells[sym][k] = sym_cell(SNAKE_PATH[k], sym);
}

static void snake_weights(double decay, double *w) {
    for (int k = 0; k < 16; k++) w[k] = pow(decay, k);
}

static double snake_score(const double *w, board_t b) {
    pthread_once(&snake_once, snake_init);
    double best = 0.0;
    for (int sym = 0; sym < 8; sym++) {
        double acc = 0.0;
        for (int k = 0; k < 16; k++) {
            int v = cell(b, snake_cells[sym][k]);
            if (v) acc += (double)(1u << v) * w[k];
        }
        if (acc > best) best = acc;
    }
    return best;
}

double nt_snake_score(uint64_t lo, uint64_t hi, double decay) {
    double w[16];
    snake_weights(decay, w);
    return snake_score(w, mk(lo, hi));
}

static inline int stage_is_tc(const net_t *net, int st) { return st < net->tc_stages; }
/* Entry i of a stage's table starts at float i << stage_shift: records of 4 floats with temporal coherence. */
static inline int stage_shift(const net_t *net, int st) { return stage_is_tc(net, st) ? 2 : 0; }
#define ENTRY_W(net, st, k, i) ((net)->w[st][k][(size_t)(i) << stage_shift(net, st)])
#define ENTRY_E(net, st, k, i) ((net)->w[st][k][((size_t)(i) << 2) + 1])      /* temporal coherence stages only */
#define ENTRY_A(net, st, k, i) ((net)->w[st][k][((size_t)(i) << 2) + 2])
static inline int stage_has_bits(const net_t *net, int st) { return net->flags && st > 0 && !stage_is_tc(net, st); }
static inline size_t bits_bytes(size_t entries) { return (entries + 7) / 8; }

void nt_free(void *p);
static void ctx_free(search_ctx_t *c);

/* The tables are gigabytes of random access. Where Linux gives huge pages only on
 * request, ask for them: far fewer TLB misses per lookup. A hint; failure is harmless. */
static void *table_calloc(size_t n, size_t size) {
    void *p = calloc(n, size);
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    const uintptr_t huge = (uintptr_t)2 << 20;
    uintptr_t lo = ((uintptr_t)p + huge - 1) & ~(huge - 1), hi = ((uintptr_t)p + n * size) & ~(huge - 1);
    if (p && hi > lo) madvise((void *)lo, hi - lo, MADV_HUGEPAGE);
#endif
    return p;
}

static net_t *net_alloc(const int *cells_flat, const int *lens, int K, int tc_stages, int flags,
                        const int64_t *bounds, int n_bounds) {
    init_tables();
    if (K < 1 || K > MAX_PATTERNS || n_bounds < 0 || n_bounds >= MAX_STAGES) return NULL;
    net_t *net = (net_t *)calloc(1, sizeof(net_t));
    if (!net) return NULL;
    net->K = K;
    net->n_bounds = n_bounds;
    net->n_stages = n_bounds + 1;
    if (tc_stages < 0) tc_stages = 0;
    if (tc_stages > net->n_stages) tc_stages = net->n_stages;
    net->tc_stages = tc_stages;
    net->flags = flags && net->n_stages > 1;
    for (int i = 0; i < n_bounds; i++) net->bounds[i] = bounds[i];
    for (int k = 0; k < K; k++) {
        int n = lens[k];
        if (n < 1 || n > 7) { nt_free(net); return NULL; }   /* 18^7 entries is the most that fits an index */
        net->len[k] = n;
        for (int j = 0; j < n; j++) {
            int c = cells_flat[k * MAX_LEN + j];
            if (c < 0 || c > 15) { nt_free(net); return NULL; }
            net->orig[k][j] = c;
        }
        for (int s = 0; s < 8; s++)
            for (int j = 0; j < n; j++) net->cells[k][s][j] = sym_cell(net->orig[k][j], s);
        for (int j = 0; j < n; j++)
            for (int s = 0; s < 16; s++) net->shuf[k][j][s] = s < 8 ? (uint8_t)net->cells[k][s][j] : 0x80;
        if (n == 6)
            for (int s = 0; s < 8; s++)
                for (int j = 0; j < 6; j++) {
                    if (j < 4) net->quad[k][16 * (s / 4) + 4 * (s % 4) + j] = (uint8_t)net->cells[k][s][j];
                    else net->pair45[k][2 * s + (j & 1)] = (uint8_t)net->cells[k][s][j];
                }
        net->size[k] = 1;
        for (int j = 0; j < n; j++) net->size[k] *= RADIX;
        for (int st = 0; st < net->n_stages; st++) {
            int ok = (net->w[st][k] = (float *)table_calloc(net->size[k] << stage_shift(net, st), sizeof(float))) != NULL;
            if (stage_has_bits(net, st))
                ok &= (net->bits[st][k] = (uint8_t *)table_calloc(bits_bytes(net->size[k]), 1)) != NULL;
            if (!ok) { nt_free(net); return NULL; }           /* out of memory: the tables are large */
        }
    }
    net->snake_decay = SNAKE_DECAY_DEFAULT;
    snake_weights(net->snake_decay, net->snake_w);
    net->version = 1;
    net->tt_bits = TT_BITS;
    return net;
}

void *nt_create_ex(const int *cells_flat, const int *lens, int K, int tc_stages,
                   const int64_t *bounds, int n_bounds) {
    return net_alloc(cells_flat, lens, K, tc_stages, 1, bounds, n_bounds);
}

/* One network per stage, from n single-stage networks with the same patterns:
 * nets[s] becomes stage s, with nothing read through from an earlier stage.
 * Weights only; this is for play, each stage having been trained on its own. */
void *nt_stack(void **nets, int n, const int64_t *bounds) {
    if (n < 1 || n > MAX_STAGES) return NULL;
    net_t *first = (net_t *)nets[0];
    for (int s = 0; s < n; s++) {
        net_t *x = (net_t *)nets[s];
        if (x->n_stages != 1 || x->K != first->K || memcmp(x->len, first->len, sizeof(first->len)) != 0 ||
            memcmp(x->orig, first->orig, sizeof(first->orig)) != 0) return NULL;
    }
    net_t *net = net_alloc(&first->orig[0][0], first->len, first->K, 0, 0, bounds, n - 1);
    if (!net) return NULL;
    for (int s = 0; s < n; s++)
        for (int k = 0; k < net->K; k++)
            for (size_t i = 0; i < net->size[k]; i++) ENTRY_W(net, s, k, i) = ENTRY_W((net_t *)nets[s], 0, k, i);
    return net;
}

/* Optimistic initialisation: every weight of every stage starts at v, so a board
 * the network has not played is worth 8K * v and the greedy policy is drawn to
 * it until its real value has been learned. Call it on a fresh network. */
void nt_fill(void *p, float v) {
    net_t *net = (net_t *)p;
    for (int st = 0; st < net->n_stages; st++)
        for (int k = 0; k < net->K; k++)
            for (size_t i = 0; i < net->size[k]; i++) ENTRY_W(net, st, k, i) = v;
    net->version++;
}

void nt_free(void *p) {
    net_t *net = (net_t *)p;
    if (!net) return;
    for (int st = 0; st < net->n_stages; st++)
        for (int k = 0; k < net->K; k++) {
            free(net->w[st][k]); free(net->bits[st][k]);
        }
    ctx_free(net->main_ctx);
    ctx_free(net->choose_ctx);
    free(net);
}

/* Pin every table in RAM so random-access lookups never hit swap. 0 on success. */
int nt_lock_memory(void *p) {
    net_t *net = (net_t *)p;
    int rc = 0;
    for (int st = 0; st < net->n_stages; st++) {
        for (int k = 0; k < net->K; k++) {
            size_t bytes = (net->size[k] << stage_shift(net, st)) * sizeof(float);
            if (net->w[st][k] && mlock(net->w[st][k], bytes) != 0) rc = -1;
            if (net->bits[st][k] && mlock(net->bits[st][k], bits_bytes(net->size[k])) != 0) rc = -1;
        }
    }
    return rc;
}

int nt_num_patterns(void *p) { return ((net_t *)p)->K; }
int nt_use_tc(void *p) { return ((net_t *)p)->tc_stages > 0; }
int nt_tc_stages(void *p) { return ((net_t *)p)->tc_stages; }
int nt_num_bounds(void *p) { return ((net_t *)p)->n_bounds; }
void nt_bounds(void *p, int64_t *out) {
    net_t *net = (net_t *)p;
    for (int i = 0; i < net->n_bounds; i++) out[i] = net->bounds[i];
}
int nt_pattern(void *p, int k, int *out) {
    net_t *net = (net_t *)p;
    for (int j = 0; j < net->len[k]; j++) out[j] = net->orig[k][j];
    return net->len[k];
}

static inline uint32_t tuple_index(board_t b, const int *cells, int n) {
    uint32_t idx = 0;
    for (int j = 0; j < n; j++) idx = idx * RADIX + (uint32_t)cell(b, cells[j]);
    return idx;
}

static inline int touched(const net_t *net, int st, int k, uint32_t i) {
    if (!net->flags || st == 0) return 1;
    if (stage_is_tc(net, st)) return ENTRY_A(net, st, k, i) != 0.0f;
    return (net->bits[st][k][i >> 3] >> (i & 7)) & 1;
}

static inline int entry_source(const net_t *net, int st, int k, uint32_t i) {
    while (st > 0 && !touched(net, st, k, i)) st--;
    return st;
}

static inline float entry_value(const net_t *net, int st, int k, uint32_t i) {
    return ENTRY_W(net, entry_source(net, st, k, i), k, i);
}

static inline float net_value_stage(const net_t *net, board_t b, int st) {
    float v = 0.0f;
    for (int k = 0; k < net->K; k++)
        for (int s = 0; s < 8; s++) v += entry_value(net, st, k, tuple_index(b, net->cells[k][s], net->len[k]));
    return v;
}

/* A board's cells as bytes, and from them the table index of every pattern under
 * every symmetry: idx[8k + s], with the entries of stage st requested from memory
 * on the way. Reading a board this way, once, is several times faster than
 * tuple_index per pattern, and gives the same indices. */
static inline void unpack_cells(board_t b, uint8_t *c) {
#ifdef NT_SIMD
    uint64_t h[2] = {_pdep_u64((uint64_t)b, 0x1F1F1F1F1F1F1F1FULL), _pdep_u64((uint64_t)(b >> 40), 0x1F1F1F1F1F1F1F1FULL)};
    memcpy(c, h, 16);
#else
    for (int i = 0; i < 16; i++) c[i] = (uint8_t)cell(b, i);
#endif
}

static inline void pattern_indices(const net_t *net, const uint8_t *c, uint32_t *idx) {
#ifdef NT_SIMD
    _Static_assert(RADIX == 18, "the multipliers below are 18 and 18 * 18");
    const __m128i bytes = _mm_loadu_si128((const __m128i *)c);
    const __m256i both = _mm256_broadcastsi128_si256(bytes);
    const __m256i w18 = _mm256_set1_epi16(0x0112), w324_1 = _mm256_set1_epi32(0x00010144), w324 = _mm256_set1_epi32(RADIX * RADIX);
    for (int k = 0; k < net->K; k++) {
        __m256i acc = _mm256_setzero_si256();
        if (net->len[k] == 6) {
            /* a*18 + b for cells (0,1) and (2,3) of every symmetry in one multiply-add, the two side by side so that
             * a second one gives (0,1)*324 + (2,3); then times 324 plus cells (4,5) */
            __m256i q = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_shuffle_epi8(both, _mm256_loadu_si256((const __m256i *)net->quad[k])),
                                                               w18), w324_1);
            __m128i p2 = _mm_maddubs_epi16(_mm_shuffle_epi8(bytes, _mm_loadu_si128((const __m128i *)net->pair45[k])),
                                           _mm256_castsi256_si128(w18));
            acc = _mm256_add_epi32(_mm256_mullo_epi32(q, w324), _mm256_cvtepu16_epi32(p2));
        } else for (int j = 0; j < net->len[k]; j++) {
            __m128i pick = _mm_shuffle_epi8(bytes, _mm_loadu_si128((const __m128i *)net->shuf[k][j]));
            acc = _mm256_add_epi32(_mm256_add_epi32(_mm256_slli_epi32(acc, 4), _mm256_slli_epi32(acc, 1)),
                                   _mm256_cvtepu8_epi32(pick));
        }
        _mm256_storeu_si256((__m256i *)(idx + 8 * k), acc);
    }
#else
    int f = 0;
    for (int k = 0; k < net->K; k++) {
        const int n = net->len[k];
        for (int s = 0; s < 8; s++) {
            const int *cells = net->cells[k][s];
            uint32_t i = 0;
            for (int j = 0; j < n; j++) i = i * RADIX + c[cells[j]];
            idx[f++] = i;
        }
    }
#endif
}

/* The entries of stage st at these indices requested from memory. */
static inline void request_entries(const net_t *net, int st, const uint32_t *idx) {
    const int sh = stage_shift(net, st);
    for (int k = 0; k < net->K; k++) {
        const float *w = net->w[st][k];
        if (sh) for (int s = 0; s < 8; s++) __builtin_prefetch(&w[(size_t)idx[8 * k + s] << 2]);
        else for (int s = 0; s < 8; s++) __builtin_prefetch(&w[idx[8 * k + s]]);
    }
}

static inline void cells_indices(const net_t *net, const uint8_t *c, int st, uint32_t *idx) {
    pattern_indices(net, c, idx);
    request_entries(net, st, idx);
}

/* The entries of one stage at these indices, added in order: pattern by pattern, symmetry by symmetry. */
static inline float sum_entries(const net_t *net, int st, const uint32_t *idx) {
    float v = 0.0f;
    int f = 0;
    if (stage_shift(net, st)) {
        for (int k = 0; k < net->K; k++) {
            const float *w = net->w[st][k];
            for (int s = 0; s < 8; s++) v += w[(size_t)idx[f++] << 2];
        }
    } else {
        for (int k = 0; k < net->K; k++) {
            const float *w = net->w[st][k];
            for (int s = 0; s < 8; s++) v += w[idx[f++]];
        }
    }
    return v;
}

/* The value of a board. Without promotion every entry is read from the board's own
 * stage: index once, then sum in the order net_value_stage uses. The same number. */
static inline float net_value(const net_t *net, board_t b) {
    if (net->flags) return net_value_stage(net, b, stage_of(b, net->bounds, net->n_bounds));
    uint8_t c[16];
    uint32_t idx[MAX_PATTERNS * 8];
    unpack_cells(b, c);
    int st = 0;
    if (net->n_bounds) {
        int64_t scale = 0;
        for (int i = 0; i < 16; i++) scale |= (int64_t)1 << c[i];
        while (st < net->n_bounds && (scale & ~(int64_t)1) >= net->bounds[st]) st++;
    }
    cells_indices(net, c, st, idx);
    return sum_entries(net, st, idx);
}

static inline void net_update_stage(net_t *net, board_t b, float delta, float alpha, float alpha_plain, int st) {
    int tc = stage_is_tc(net, st);
    float step = (tc ? alpha : alpha_plain) * delta / (float)(net->K * 8);
    for (int k = 0; k < net->K; k++) {
        for (int s = 0; s < 8; s++) {
            uint32_t i = tuple_index(b, net->cells[k][s], net->len[k]);
            if (st > 0 && !touched(net, st, k, i)) {   /* promotion: start from the previous stage's entry */
                int src = entry_source(net, st - 1, k, i);
                ENTRY_W(net, st, k, i) = ENTRY_W(net, src, k, i);
                if (tc && stage_is_tc(net, src)) {      /* and inherit its adaptive-rate state */
                    ENTRY_E(net, st, k, i) = ENTRY_E(net, src, k, i);
                    ENTRY_A(net, st, k, i) = ENTRY_A(net, src, k, i);
                }
            }
            if (tc) {
                float E = ENTRY_E(net, st, k, i), A = ENTRY_A(net, st, k, i);
                float beta = (A == 0.0f) ? 1.0f : fabsf(E) / A;
                ENTRY_W(net, st, k, i) += step * beta;
                ENTRY_E(net, st, k, i) = E + delta;
                ENTRY_A(net, st, k, i) = A + fabsf(delta);
            } else {
                ENTRY_W(net, st, k, i) += step;
                if (stage_has_bits(net, st)) net->bits[st][k][i >> 3] |= (uint8_t)(1 << (i & 7));
            }
        }
    }
}

static inline void net_update(net_t *net, board_t b, float delta, float alpha, float alpha_plain) {
    net_update_stage(net, b, delta, alpha, alpha_plain, stage_of(b, net->bounds, net->n_bounds));
}

/* ------------------------------------------------------------------ public --- */

/* Boards cross the C API as two 64-bit halves. */
void nt_move(uint64_t lo, uint64_t hi, int dir, int *reward, uint64_t *out_lo, uint64_t *out_hi) {
    init_tables();
    board_t r = do_move(mk(lo, hi), dir, reward);
    *out_lo = lo64(r);
    *out_hi = hi64(r);
}

void nt_spawn(uint64_t lo, uint64_t hi, uint64_t *rng, uint64_t *out_lo, uint64_t *out_hi) {
    board_t r = spawn(mk(lo, hi), rng);
    *out_lo = lo64(r);
    *out_hi = hi64(r);
}

float nt_value(void *p, uint64_t lo, uint64_t hi) { return net_value((net_t *)p, mk(lo, hi)); }

void nt_update(void *p, uint64_t lo, uint64_t hi, float delta, float alpha, float alpha_plain) {
    net_t *net = (net_t *)p;
    net_update(net, mk(lo, hi), delta, alpha, alpha_plain);
    net->version++;
}

float nt_value_stage(void *p, uint64_t lo, uint64_t hi, int stage) {
    net_t *net = (net_t *)p;
    board_t b = mk(lo, hi);
    if (stage < 0 || stage >= net->n_stages) return net_value(net, b);
    return net_value_stage(net, b, stage);
}

void nt_update_stage(void *p, uint64_t lo, uint64_t hi, float delta, float alpha, float alpha_plain, int stage) {
    net_t *net = (net_t *)p;
    board_t b = mk(lo, hi);
    if (stage < 0 || stage >= net->n_stages) net_update(net, b, delta, alpha, alpha_plain);
    else net_update_stage(net, b, delta, alpha, alpha_plain, stage);
    net->version++;
}

/* ----------------------------------------------------------------- threads --- */

/* Run `fn(job)` on `threads` threads and wait. The job is shared: workers pull
 * game indices from its atomic counter, so fast cores simply take more games. */
static void run_workers(void *(*fn)(void *), void *job, int threads) {
    if (threads < 1) threads = 1;
    pthread_t *tid = (pthread_t *)malloc(sizeof(pthread_t) * (size_t)threads);
    int started = 0;
    while (tid && started < threads && pthread_create(&tid[started], NULL, fn, job) == 0) started++;
    if (started == 0) fn(job);                       /* no thread could start: do the work here */
    for (int t = 0; t < started; t++) pthread_join(tid[t], NULL);
    free(tid);
}

/* ---------------------------------------------------------------- learning --- */

/* Single-stage fast path. A board's table indices are computed once, from its
 * cells unpacked to bytes, and kept: the afterstate chosen at one step is the one
 * updated at the next, so its indices are reused for the read and the write. The
 * sums run in the same order as net_value / net_update_stage, so a single-threaded
 * run gives the same weights bit for bit. */
#define MAX_FEATS (MAX_PATTERNS * 8)

static inline void feat_indices(const net_t *net, board_t b, uint32_t *idx) {
    uint8_t c[16];
    unpack_cells(b, c);
    cells_indices(net, c, 0, idx);
}

static inline float feat_value(const net_t *net, const uint32_t *idx) { return sum_entries(net, 0, idx); }

static inline void feat_update(net_t *net, const uint32_t *idx, float delta, float alpha, float alpha_plain) {
    int tc = stage_is_tc(net, 0);
    float step = (tc ? alpha : alpha_plain) * delta / (float)(net->K * 8);
    int f = 0;
    if (tc) {
        for (int k = 0; k < net->K; k++) {
            float *w = net->w[0][k];
            for (int s = 0; s < 8; s++) {
                float *t = &w[(size_t)idx[f++] << 2];          /* weight, error sum, absolute error sum */
                float E = t[1], A = t[2];
                float beta = (A == 0.0f) ? 1.0f : fabsf(E) / A;
                t[0] += step * beta;
                t[1] = E + delta;
                t[2] = A + fabsf(delta);
            }
        }
    } else {
        for (int k = 0; k < net->K; k++) {
            float *w = net->w[0][k];
            for (int s = 0; s < 8; s++) w[idx[f++]] += step;
        }
    }
}

/* The expected-value target (Wang and Matsuzaki): what an afterstate is worth
 * averaged over every tile that can appear on it, a 2 nine times in ten, each
 * followed by the best move's reward and value (nothing when no move is left).
 * Plain TD samples one of these outcomes per update; this uses them all, at the
 * price of up to 30 times the lookups. */
static float expected_target(const net_t *net, board_t after) {
    int empty = 0;
    double sum = 0.0;
    board_t seen_key[256];                               /* values already read in this call; no board is 0 after a move */
    float seen_val[256];
    memset(seen_key, 0, sizeof seen_key);
    for (int i = 0; i < 16; i++) {
        if (cell(after, i)) continue;
        empty++;
        for (int v = 1; v <= 2; v++) {
            board_t s = after | put(v, i);
            float best = 0.0f;
            int any = 0;
            if (!net->flags && !net->n_bounds) {     /* one stage: index the four afterstates, then read them */
                board_t a[4];
                int r[4];
                uint32_t idx[4][MAX_PATTERNS * 8];
                int slot[4], hit[4];
                float hv[4];
                for (int d = 0; d < 4; d++) {
                    a[d] = do_move(s, d, &r[d]);
                    if (a[d] == s) continue;
                    slot[d] = (int)(hash128(a[d]) >> 56);            /* spawns in one line often slide to the same board */
                    hit[d] = seen_key[slot[d]] == a[d];
                    if (hit[d]) hv[d] = seen_val[slot[d]];           /* read now: a later miss may take the slot */
                    else feat_indices(net, a[d], idx[d]);
                }
                for (int d = 0; d < 4; d++) {
                    if (a[d] == s) continue;
                    float va;
                    if (hit[d]) va = hv[d];
                    else { va = feat_value(net, idx[d]); seen_key[slot[d]] = a[d]; seen_val[slot[d]] = va; }
                    float q = (float)r[d] + va;
                    if (!any || q > best) { best = q; any = 1; }
                }
            } else
            for (int d = 0; d < 4; d++) {
                int r;
                board_t a = do_move(s, d, &r);
                if (a == s) continue;
                float q = (float)r + net_value(net, a);
                if (!any || q > best) { best = q; any = 1; }
            }
            sum += (v == 1 ? 0.9 : 0.1) * (double)best;
        }
    }
    return empty ? (float)(sum / empty) : 0.0f;
}

float nt_expected_target(void *p, uint64_t lo, uint64_t hi) { return expected_target((net_t *)p, mk(lo, hi)); }

/* Not for use while games are being played on other threads. Single-stage training only; not with expect.
 * frozen: a network (any stages) whose value, after tile downgrading, the stopping afterstate is worth; or NULL. */
void nt_set_stop(void *p, int64_t scale, float bonus, void *frozen) {
    net_t *net = (net_t *)p;
    net->stop_scale = scale < 0 ? 0 : scale;
    net->stop_bonus = bonus;
    net->stop_net = (const net_t *)frozen;
}
int64_t nt_get_stop_scale(void *p) { return ((net_t *)p)->stop_scale; }

/* Not for use while games are being played on other threads. Single-stage networks only. */
void nt_set_expect(void *p, int on) { ((net_t *)p)->expect = on != 0; }
int nt_get_expect(void *p) { return ((net_t *)p)->expect; }

static board_t downgrade(board_t b);

/* start: the board a game begins from, or 0 for a new game (two random tiles). With stop_scale, the game ends
 * at the first afterstate that reaches it: that afterstate and the one before learn its fixed worth instead. */
static void learn_game_single(net_t *net, board_t start, float alpha, float alpha_plain, uint64_t *rng, int64_t *score, int32_t *maxtile, int32_t *nmoves) {
    const size_t fbytes = sizeof(uint32_t) * (size_t)net->K * 8;
    uint32_t idx[4][MAX_FEATS], pidx[MAX_FEATS];
    board_t b = start ? start : spawn(spawn(0, rng), rng);
    int have_prev = 0;
    board_t pafter = 0;
    int64_t sc = 0;
    int32_t mv = 0;
    for (;;) {
        board_t after[4];
        int r[4];
        for (int d = 0; d < 4; d++) {
            after[d] = do_move(b, d, &r[d]);
            if (after[d] != b) feat_indices(net, after[d], idx[d]);
        }
        int best = -1;
        float bestv = 0.0f, bestval = 0.0f;
        for (int d = 0; d < 4; d++) {
            if (after[d] == b) continue;
            float va = feat_value(net, idx[d]);
            float v = (float)r[d] + va;
            if (best < 0 || v > bestv) { bestv = v; best = d; bestval = va; }
        }
        if (best >= 0 && net->stop_scale && board_scale(after[best]) >= net->stop_scale) {
            float worth = net->stop_bonus + (net->stop_net ? net_value(net->stop_net, downgrade(after[best])) : 0.0f);
            if (have_prev) feat_update(net, pidx, (float)r[best] + worth - feat_value(net, pidx), alpha, alpha_plain);
            feat_update(net, idx[best], worth - feat_value(net, idx[best]), alpha, alpha_plain);
            sc += r[best];
            mv++;
            b = after[best];
            break;
        }
        if (have_prev && net->expect) {          /* every outcome of the previous afterstate, this one included */
            float target = expected_target(net, pafter);
            feat_update(net, pidx, target - feat_value(net, pidx), alpha, alpha_plain);
            if (best < 0) break;
        } else {
            if (best < 0) {
                if (have_prev) feat_update(net, pidx, 0.0f - feat_value(net, pidx), alpha, alpha_plain);
                break;
            }
            if (have_prev) feat_update(net, pidx, (float)r[best] + bestval - feat_value(net, pidx), alpha, alpha_plain);
        }
        memcpy(pidx, idx[best], fbytes);
        pafter = after[best];
        have_prev = 1;
        sc += r[best];
        mv++;
        b = spawn(after[best], rng);
    }
    *score = sc;
    *maxtile = max_exp(b) ? (1 << max_exp(b)) : 0;
    *nmoves = mv;
}

static void learn_game(net_t *net, board_t start, float alpha, float alpha_plain, uint64_t *rng, int64_t *score, int32_t *maxtile, int32_t *nmoves) {
    if (net->n_stages == 1) { learn_game_single(net, start, alpha, alpha_plain, rng, score, maxtile, nmoves); return; }
    board_t b = start ? start : spawn(spawn(0, rng), rng);
    board_t prev = 0;
    int have_prev = 0;
    int64_t sc = 0;
    int32_t mv = 0;
    for (;;) {
        int best = -1, bestr = 0;
        float bestv = 0.0f, bestval = 0.0f;
        board_t besta = 0;
        for (int d = 0; d < 4; d++) {
            int r;
            board_t a = do_move(b, d, &r);
            if (a == b) continue;
            float va = net_value(net, a);
            float v = (float)r + va;
            if (best < 0 || v > bestv) { bestv = v; best = d; besta = a; bestr = r; bestval = va; }
        }
        if (best < 0) {
            if (have_prev) net_update(net, prev, 0.0f - net_value(net, prev), alpha, alpha_plain);
            break;
        }
        if (have_prev) net_update(net, prev, (float)bestr + bestval - net_value(net, prev), alpha, alpha_plain);
        prev = besta;
        have_prev = 1;
        sc += bestr;
        mv++;
        b = spawn(besta, rng);
    }
    *score = sc;
    *maxtile = max_exp(b) ? (1 << max_exp(b)) : 0;
    *nmoves = mv;
}

typedef struct {
    net_t *net;
    long *next, n;   /* next: the shared game counter */
    float alpha, alpha_plain;
    uint64_t seed;
    const board_t *starts;
    long n_starts;
    int64_t *scores;
    int32_t *maxtiles, *moves;
} train_job_t;

static void *train_worker(void *arg) {
    train_job_t *j = (train_job_t *)arg;
    for (;;) {
        long g = __atomic_fetch_add(j->next, 1, __ATOMIC_RELAXED);
        if (g >= j->n) break;
        uint64_t rng = game_seed(j->seed, g);
        board_t start = j->n_starts > 0 ? j->starts[rng_next(&rng) % (uint64_t)j->n_starts] : 0;
        learn_game(j->net, start, j->alpha, j->alpha_plain, &rng, &j->scores[g], &j->maxtiles[g], &j->moves[g]);
    }
    return NULL;
}

static board_t *unpack_boards(const uint64_t *lohi, long *n) {
    board_t *b = (*n > 0 && lohi) ? (board_t *)malloc(sizeof(board_t) * (size_t)*n) : NULL;
    if (!b) { *n = 0; return NULL; }
    for (long i = 0; i < *n; i++) b[i] = mk(lohi[2 * i], lohi[2 * i + 1]);
    return b;
}

/* starts_lohi: n_starts boards as (lo, hi) pairs. When given, every game begins
 * from one of them, drawn at random, and its score counts from there. This is how
 * a later stage is trained on its own: from boards an earlier network reached. */
void nt_train_from(void *p, long games, int threads, float alpha, float alpha_plain, uint64_t seed,
                   const uint64_t *starts_lohi, long n_starts,
                   int64_t *scores, int32_t *maxtiles, int32_t *moves) {
    net_t *net = (net_t *)p;
    board_t *starts = unpack_boards(starts_lohi, &n_starts);
    long next = 0;
    train_job_t job = {net, &next, games, alpha, alpha_plain, seed, starts, n_starts, scores, maxtiles, moves};
    run_workers(train_worker, &job, threads);
    free(starts);
    net->version++;
}

void nt_train(void *p, long games, int threads, float alpha, float alpha_plain, uint64_t seed,
              int64_t *scores, int32_t *maxtiles, int32_t *moves) {
    nt_train_from(p, games, threads, alpha, alpha_plain, seed, NULL, 0, scores, maxtiles, moves);
}

/* ------------------------------------------------------------- expectimax --- */

/* use_tt = 0 gives a context without a transposition table, for searches made
 * while the weights are being updated (cached values would go stale at once). */
static search_ctx_t *ctx_create_tt(net_t *net, double cutoff, int use_tt) {
    search_ctx_t *c = (search_ctx_t *)calloc(1, sizeof(search_ctx_t));
    c->bits = net->tt_bits;
    c->tt = use_tt ? (tt_entry_t *)table_calloc(((size_t)1 << c->bits) + ((size_t)1 << LEAF_BITS), sizeof(tt_entry_t)) : NULL;
    c->cutoff = cutoff;
    c->net = net;
    c->version = net->version;
    c->heur_sym = -1;
    return c;
}

static search_ctx_t *ctx_create(net_t *net, double cutoff) {
    return ctx_create_tt(net, cutoff, 1);
}

/* A new game on this context: per-game choices (the sticky heuristic orientation) are made afresh. */
static void ctx_new_game(search_ctx_t *c) { c->heur_sym = -1; }

static void ctx_sync(search_ctx_t *c, double cutoff) {
    if (c->version != c->net->version || c->cutoff != cutoff) {
        if (c->tt) memset(c->tt, 0, (((size_t)1 << c->bits) + ((size_t)1 << LEAF_BITS)) * sizeof(tt_entry_t));
        c->version = c->net->version;
        c->cutoff = cutoff;
    }
}

static void ctx_free(search_ctx_t *c) {
    if (!c) return;
    free(c->tt);
    free(c->hleaf);
    free(c);
}

static double max_node(search_ctx_t *c, board_t b, int depth, double prob);

/* Random-spawn search leaves: the tables, plus the snake-order bonus when the net
 * has a leaf weight (a heuristic player on empty tables). */
static inline double leaf_value(const net_t *net, board_t a) {
    double v = net_value(net, a);
    if (net->leaf_snake > 0.0) v += net->leaf_snake * snake_score(net->snake_w, a);
    return v;
}

/* Both setters bump the version: values cached by a search are stale afterwards.
 * Call them between searches, not while games are being played on other threads. */
void nt_set_snake_decay(void *p, double d) {
    net_t *net = (net_t *)p;
    if (net->snake_decay == d) return;
    net->snake_decay = d;
    snake_weights(d, net->snake_w);
    net->version++;
}

double nt_snake_decay(void *p) { return ((net_t *)p)->snake_decay; }

void nt_set_leaf_snake(void *p, double w) {
    net_t *net = (net_t *)p;
    if (w < 0.0) w = 0.0;
    if (net->leaf_snake == w) return;
    net->leaf_snake = w;
    net->version++;
}

double nt_leaf_snake(void *p) { return ((net_t *)p)->leaf_snake; }

/* The table keeps values exactly as computed (doubles), so a hit returns what the
 * search would have found again and, with no probability cutoff, the move chosen
 * never depends on what the table happens to hold: play is the same for any table
 * size or thread count.
 * Leaves are kept too (as depth 0, stored +1 so an empty slot matches nothing):
 * one probe is far cheaper than a board's table lookups. */
/* A max node whose children are all leaves: the four afterstates are probed, indexed
 * and prefetched together, then summed, each in net_value's order. The same numbers. */
static double max_leaf(search_ctx_t *c, board_t b) {
    const net_t *net = c->net;
    if (net->flags || net->leaf_snake > 0.0) return max_node(c, b, 0, 1.0);
    board_t a[4];
    int r[4], st[4], hit[4];
    double val[4];
    tt_entry_t *e[4];
    uint32_t idx[4][MAX_PATTERNS * 8];
    for (int d = 0; d < 4; d++) {
        a[d] = do_move(b, d, &r[d]);
        e[d] = (a[d] != b && c->tt) ? leaf_slot(c, a[d]) : NULL;
        if (e[d]) __builtin_prefetch(e[d]);
    }
    for (int d = 0; d < 4; d++) {
        hit[d] = 0;
        if (a[d] == b) continue;
        if (e[d] && e[d]->key == a[d] && e[d]->depth == 1) { hit[d] = 1; val[d] = e[d]->val; continue; }
        uint8_t cc[16];
        unpack_cells(a[d], cc);
        int s0 = 0;
        if (net->n_bounds) {
            int64_t scale = 0;
            for (int i = 0; i < 16; i++) scale |= (int64_t)1 << cc[i];
            while (s0 < net->n_bounds && (scale & ~(int64_t)1) >= net->bounds[s0]) s0++;
        }
        st[d] = s0;
        cells_indices(net, cc, s0, idx[d]);
    }
    double best = 0.0;
    int any = 0;
    for (int d = 0; d < 4; d++) {
        if (a[d] == b) continue;
        if (!hit[d]) {
            val[d] = (double)sum_entries(net, st[d], idx[d]);
            if (e[d]) { e[d]->key = a[d]; e[d]->depth = 1; e[d]->val = val[d]; }
        }
        double v = (double)r[d] + val[d];
        if (!any || v > best) { best = v; any = 1; }
    }
    return best;
}

static double chance_node(search_ctx_t *c, board_t after, int depth, double prob) {
    if (prob < c->cutoff) depth = 0;
    tt_entry_t *e = !c->tt ? NULL : depth == 0 ? leaf_slot(c, after) : &c->tt[tt_hash(c, after)];
    if (e && e->key == after && e->depth == depth + 1) return e->val;
    if (depth == 0) {
        double v = leaf_value(c->net, after);
        if (e) { e->key = after; e->depth = 1; e->val = v; }
        return v;
    }
    int empty = count_empty(after);
    double p2 = prob * 0.9 / empty, p4 = prob * 0.1 / empty, sum = 0.0;
    for (int i = 0; i < 16; i++) {
        if (cell(after, i) != 0) continue;
        if (depth == 1) {
            sum += 0.9 * max_leaf(c, after | (put(1, i)));
            sum += 0.1 * max_leaf(c, after | (put(2, i)));
            continue;
        }
        sum += 0.9 * max_node(c, after | (put(1, i)), depth - 1, p2);
        sum += 0.1 * max_node(c, after | (put(2, i)), depth - 1, p4);
    }
    double v = sum / empty;
    if (e) {
        e->key = after;
        e->depth = (uint8_t)(depth + 1);
        e->val = v;
    }
    return v;
}

static double max_node(search_ctx_t *c, board_t b, int depth, double prob) {
    double best = 0.0;
    int any = 0;
    for (int d = 0; d < 4; d++) {
        int r;
        board_t a = do_move(b, d, &r);
        if (a == b) continue;
        double v = (double)r + chance_node(c, a, depth, prob);
        if (!any || v > best) { best = v; any = 1; }
    }
    return best;
}

/* Tile downgrading (Guei et al. 2022): halve every tile above the largest tile
 * value that is missing below the board's maximum. The gap closes, every merge
 * stays possible and no new one appears, and the board lands where the tables
 * have seen far more training. Used at the search root only, for choosing the
 * move, once the board holds the network's threshold tile. */
static board_t downgrade(board_t b) {
    unsigned present = cells_present(b);
    int gap = 30 - __builtin_clz(present | 1u);              /* below the largest tile */
    while (gap >= 1 && ((present >> gap) & 1)) gap--;
    if (gap < 1) return b;
#ifdef NT_SIMD
    __m128i c = cell_bytes(b);
    c = _mm_add_epi8(c, _mm_cmpgt_epi8(c, _mm_set1_epi8((char)gap)));   /* -1 on every cell above the gap */
    return mk(_pext_u64((uint64_t)_mm_cvtsi128_si64(c), 0x1F1F1F1F1F1F1F1FULL) |
                  _pext_u64((uint64_t)_mm_extract_epi64(c, 1), 0x1F1F1F1F1F1F1F1FULL) << 40,
              _pext_u64((uint64_t)_mm_extract_epi64(c, 1), 0x1F1F1F1F1F1F1F1FULL) >> 24);
#else
    board_t out = 0;
    for (int i = 0; i < 16; i++) {
        int v = cell(b, i);
        out |= put(v > gap ? v - 1 : v, i);
    }
    return out;
#endif
}

void nt_downgrade(uint64_t lo, uint64_t hi, uint64_t *out_lo, uint64_t *out_hi) {
    board_t r = downgrade(mk(lo, hi));
    *out_lo = lo64(r);
    *out_hi = hi64(r);
}

/* Not for use while games are being played on other threads. */
void nt_set_downgrade(void *p, int exp) { ((net_t *)p)->downgrade = exp < 0 ? 0 : exp; }
int nt_get_downgrade(void *p) { return ((net_t *)p)->downgrade; }

/* Not for use while games are being played on other threads. bits: 2^bits entries
 * of 32 bytes per search thread (plus the 2^LEAF_BITS entries kept for leaves). caps: 17 depths indexed by the root's empty cells
 * (0 = no cap), or NULL to clear: crowded boards get the deep search, open ones,
 * where a spawn rarely decides anything, a shallow one. */
static void drop_ctx(search_ctx_t **c) {
    ctx_free(*c); *c = NULL;
}

void nt_set_tt_bits(void *p, int bits) {
    net_t *net = (net_t *)p;
    if (bits < 10) bits = 10;
    if (bits > TT_BITS_MAX) bits = TT_BITS_MAX;
    if (bits == net->tt_bits) return;
    net->tt_bits = bits;
    drop_ctx(&net->main_ctx);                            /* rebuilt at the new size on the next search */
    drop_ctx(&net->choose_ctx);
}

int nt_get_tt_bits(void *p) { return ((net_t *)p)->tt_bits; }

void nt_set_depth_caps(void *p, const int *caps) {
    net_t *net = (net_t *)p;
    for (int i = 0; i < 17; i++) net->depth_cap[i] = caps && caps[i] > 0 ? caps[i] : 0;
}

void nt_get_depth_caps(void *p, int *out) {
    for (int i = 0; i < 17; i++) out[i] = ((net_t *)p)->depth_cap[i];
}

void nt_set_eg_bonus(void *p, double v) { ((net_t *)p)->eg_bonus = v; }
double nt_get_eg_bonus(void *p) { return ((net_t *)p)->eg_bonus; }

void nt_set_deep(void *p, int depth, unsigned need) {
    net_t *net = (net_t *)p;
    net->deep_depth = depth > 0 ? depth : 0;
    net->deep_need = need;
}

int nt_get_deep(void *p, unsigned *need) { *need = ((net_t *)p)->deep_need; return ((net_t *)p)->deep_depth; }

/* ------------------------------------------------------------- endgame --- */

/* Exact tables for the end of the game, used to choose the move once a board qualifies.
 *
 * A board qualifies with k locked tiles when, in one of its eight orientations, 32768, 16384, ... down to
 * 32768 >> (k-1) sit one each on the first k cells of the snake (0 1 2 3, 7 6 5 4, 8 9 10 11, 15 14 13 12) and
 * every other tile is at most the last of them. The n = 16 - k other cells are in play. A move is allowed if
 * it leaves the locked cells as they are and makes no tile in play larger than the last locked one; merging a
 * tile into the last locked one wins (the ladder then merges upward, counted as certain); a tile of half the
 * last locked one on the next snake cell may be taken as locked too (the better of the two is used).
 * Value = chance of winning with the best allowed move each turn, solved by recursion with a memo (every move
 * adds a tile, so there are no cycles). Restricting the moves makes it a floor on perfect play.
 *
 * The memo is shared by every network and thread, filled on demand under one lock. Tables with 8 or more
 * locked tiles are arrays of every position; larger ones keep only the positions reached, 7 bytes each (the
 * index in 40 bits, the value in 16: steps of 1/65535), in maps of 2^EG_BITS slots (2^(EG_BITS-2) for 7 locked).
 * Values are what the memo returns, so play is the same whatever order positions were first reached in. */
#define EG_MIN 5
/* Formations ("families"): each is an order of cells. The k largest tiles lie on its first k cells, the next rung
 * goes on cell k and the other cells are in play. Family 0 is the snake: the only one solved on demand. Others
 * come only from tables built in advance (nt_endgame_load with their path). */
#define EG_FAM 8
static int eg_path[EG_FAM][16] = {{0, 1, 2, 3, 7, 6, 5, 4, 8, 9, 10, 11, 15, 14, 13, 12}};
static int eg_nfam = 1;
/* eg_kvalid[f]: tables of family f are used up to this many locked tiles: the longest prefix of its path in which
 * consecutive cells are neighbours (beyond it a merge into the last locked tile does not collapse the ladder). */
static int eg_kvalid[EG_FAM] = {15};
/* eg_lift[f] (g): sub-goal tables. The i-th locked tile is 2^(15 - i - g), so the last one is 2^(16 - k - g) and
 * tiles in play go up to it: a gap in the ladder is being filled (with 32768 16384 | 4096 2048 1024 the 8192 is
 * being built: g = 1, the tiles above the gap read as boulders). Their value is the chance of filling the gap. */
static int eg_lift[EG_FAM];
/* eg_wob[f]: wobble tables (endgame_build.c --wobble). The locked tiles after the last full row of the path (the
 * block) may slide along their row; a position is (offset, tiles in play), the free cells being the path cells
 * from the row's start on minus the block's (eg_free), offset-major in the file. Rows run along the path 4 cells
 * at a time. Merging into the last locked tile wins with the block at home (offset 0). */
static int eg_wob[EG_FAM];
static int eg_noff[EG_FAM][16];
static uint8_t eg_free[EG_FAM][16][4][16];   /* path index of free cell j of table k at offset o */
static inline int eg_rowstart(int k) { return ((k - 1) / 4) * 4; }
#define EG_SNAKE eg_path[0]

static int eg_chain(const int *path) {
    int k = 1;
    while (k < 16) {
        int a = path[k - 1], b = path[k], dr = a / 4 - b / 4, dc = a % 4 - b % 4;
        if (dr * dr + dc * dc != 1) break;
        k++;
    }
    return k > 15 ? 15 : k;
}
static pthread_mutex_t eg_lock = PTHREAD_MUTEX_INITIALIZER;
static float *eg_dense[16];
static uint32_t *eg_klo[16]; static uint8_t *eg_khi[16]; static uint16_t *eg_val[16];
/* Maps of 2^31 slots or more use 4 bytes a slot instead: an index is first mixed by a 40-bit bijection h; the
 * slot it starts from holds the low bits of h, so the word only needs the high bits of h (q), how far the entry
 * sits from its starting slot (off) and the value. 0 = empty. Entries that would sit too far are not stored. */
static uint32_t *eg_w32[16]; static int eg_wbits[16];
static uint64_t eg_cap[16], eg_used[16];
static int eg_bits = 29, eg_full = 0;
/* Tables built whole in advance (nt_endgame_load): every position of a capped space, 2 bytes each, mapped read-only
 * from files; no lock needed. The tile on the j-th free snake cell of table k is at most 2^eg_tcap[k][j] (n = 16 - k
 * without caps); a board that does not fit is not a position of that table and a move that breaks a cap is not
 * allowed. Index (layout 2 of notes/tb/build2.c): positions sorted by the sum of the tiles in play (in units of 2),
then by rank within the sum, the first free cell most significant: offs[s] + the sum over cells of eg_rank[k][j]
at (sum left, tile), the number of ways to fill the later cells with what is left when cell j holds less. */
static uint16_t *eg_pre[EG_FAM][16];
static uint64_t *eg_offs[EG_FAM][16], *eg_rank[EG_FAM][16][16], eg_psize[EG_FAM][16];
static int eg_tcap[EG_FAM][16][16];

static inline int eg_units(int e) { return e ? 1 << (e - 1) : 0; }

static inline int eg_fits_o(int f, const uint8_t *b, int k, int o) {
    const int *P = eg_path[f];
    for (int j = 0; j < 16 - k; j++) if (b[P[eg_free[f][k][o][j]]] > eg_tcap[f][k][j]) return 0;
    return 1;
}
static inline int eg_fits(int f, const uint8_t *b, int k) { return eg_fits_o(f, b, k, 0); }

static void eg_free_set(int f, int wob) {                      /* the free cells of every table and offset */
    for (int k = 1; k < 16; k++) {
        int rs = eg_rowstart(k), L = k - rs;
        eg_noff[f][k] = wob ? 4 - L + 1 : 1;
        for (int o = 0; o < eg_noff[f][k]; o++) {
            int j = 0;
            for (int q = wob ? rs : k; q < 16; q++)
                if (q < rs + o || q >= rs + o + L) eg_free[f][k][o][j++] = (uint8_t)q;
        }
    }
}

static void eg_caps_init(void) {
    for (int f = 0; f < EG_FAM; f++) {
        for (int k = 0; k < 16; k++) for (int j = 0; j < 16; j++) eg_tcap[f][k][j] = 16 - k;
        eg_free_set(f, 0);
    }
}
static pthread_once_t eg_caps_once = PTHREAD_ONCE_INIT;
static void eg_caps_default(void) { pthread_once(&eg_caps_once, eg_caps_init); }   /* no caps: tiles in play up to n */

static int eg_slide(uint8_t *l) {
    uint8_t t[4]; int n = 0, changed = 0;
    for (int i = 0; i < 4; i++) if (l[i]) t[n++] = l[i];
    uint8_t o[4] = {0, 0, 0, 0}; int m = 0;
    for (int i = 0; i < n;) {
        if (i + 1 < n && t[i] == t[i + 1]) { o[m++] = (uint8_t)(t[i] + 1); i += 2; }
        else o[m++] = t[i++];
    }
    for (int i = 0; i < 4; i++) { if (l[i] != o[i]) changed = 1; l[i] = o[i]; }
    return changed;
}

/* dir: 0 up, 1 right, 2 down, 3 left, as do_move */
static int eg_move(const uint8_t *b, int dir, uint8_t *out) {
    int changed = 0;
    memcpy(out, b, 16);
    for (int i = 0; i < 4; i++) {
        uint8_t l[4]; int c[4];
        for (int j = 0; j < 4; j++)
            c[j] = dir == 0 ? 4 * j + i : dir == 2 ? 4 * (3 - j) + i : dir == 3 ? 4 * i + j : 4 * i + (3 - j);
        for (int j = 0; j < 4; j++) l[j] = b[c[j]];
        changed |= eg_slide(l);
        for (int j = 0; j < 4; j++) out[c[j]] = l[j];
    }
    return changed;
}

static uint64_t eg_index(const uint8_t *b, int k) {
    int n = 16 - k; uint64_t idx = 0;
    for (int i = 15; i >= k; i--) idx = idx * (uint64_t)(n + 1) + b[EG_SNAKE[i]];
    return idx;
}

static uint64_t eg_pow(uint64_t b, int e) { uint64_t r = 1; while (e--) r *= b; return r; }

static int eg_alloc(int k) {                                  /* under eg_lock */
    if (eg_dense[k] || eg_klo[k] || eg_w32[k]) return 0;
    if (k >= 8) {
        uint64_t size = eg_pow((uint64_t)(17 - k), 16 - k);
        float *t = (float *)malloc(size * sizeof(float));
        if (!t) { eg_full = 1; return -1; }
        for (uint64_t i = 0; i < size; i++) t[i] = -1.0f;
        eg_dense[k] = t;
        return 0;
    }
    /* 5 locked: 2^eg_bits slots; 6: at most 2^31; 7: two bits fewer, at most 2^27 (it never needed more) */
    int bits = k == 5 ? eg_bits : k == 6 ? (eg_bits < 31 ? eg_bits : 31) : (eg_bits - 2 < 27 ? eg_bits - 2 : 27);
    uint64_t cap = (uint64_t)1 << bits;
    if (bits >= 31) {
        uint32_t *w = (uint32_t *)calloc(cap, 4);
        if (!w) { eg_full = 1; return -1; }
        eg_cap[k] = cap; eg_wbits[k] = bits; eg_w32[k] = w;
        return 0;
    }
    uint32_t *klo = (uint32_t *)malloc(cap * 4);
    uint8_t *khi = (uint8_t *)malloc(cap);
    uint16_t *val = (uint16_t *)malloc(cap * 2);
    if (!klo || !khi || !val) { free(klo); free(khi); free(val); eg_full = 1; return -1; }   /* all or nothing */
    memset(khi, 0xFF, cap);                                   /* an index never has 0xFF in its top byte */
    eg_cap[k] = cap; eg_klo[k] = klo; eg_khi[k] = khi; eg_val[k] = val;
    return 0;
}

static inline uint64_t eg_slot(int k, uint64_t key) {
    uint64_t x = key; x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33;
    uint64_t m = eg_cap[k] - 1, i = x & m;
    uint32_t lo = (uint32_t)key; uint8_t hi = (uint8_t)(key >> 32);
    while (eg_khi[k][i] != 0xFF && !(eg_klo[k][i] == lo && eg_khi[k][i] == hi)) i = (i + 1) & m;
    return i;
}

static inline uint64_t eg_mix40(uint64_t x) {             /* a bijection on 40 bits */
    const uint64_t M = ((uint64_t)1 << 40) - 1;
    x = (x * 0x9E3779B97F4A7C15ULL) & M; x ^= x >> 20;
    x = (x * 0xC2B2AE3D27D4EB4FULL) & M; x ^= x >> 20;
    return x;
}

/* 4-byte map: word = 1 | off (bits-25 bits, at most 8) | q (40-bits bits) | value (16 bits), from the top.
 * Returns the slot holding key, or the empty slot where it goes, or UINT64_MAX if it would sit too far. */
static inline uint64_t eg_w32_slot(int k, uint64_t key, int *found) {
    int bits = eg_wbits[k], qbits = 40 - bits, obits = 31 - 16 - qbits;
    if (obits > 8) obits = 8;
    uint64_t h = eg_mix40(key), m = eg_cap[k] - 1, home = h & m, q = h >> bits;
    for (uint64_t off = 0; off < ((uint64_t)1 << obits); off++) {
        uint64_t i = (home + off) & m;
        uint32_t w = eg_w32[k][i];
        if (!w) { *found = 0; return i; }
        if (((w >> 16) & (((uint32_t)1 << qbits) - 1)) == q && ((w >> (16 + qbits)) & (((uint32_t)1 << obits) - 1)) == off) {
            *found = 1; return i;
        }
    }
    *found = 0;
    return UINT64_MAX;
}

static inline uint32_t eg_w32_word(int k, uint64_t key, uint64_t slot, uint16_t v) {
    int bits = eg_wbits[k], qbits = 40 - bits;
    uint64_t h = eg_mix40(key), m = eg_cap[k] - 1, off = (slot - (h & m)) & m, q = h >> bits;
    return (uint32_t)1 << 31 | (uint32_t)(off << (16 + qbits)) | (uint32_t)(q << 16) | v;
}

static float eg_value(int f, const uint8_t *b, int k);
static float eg_value_o(int f, const uint8_t *b, int k, int o);

/* the expected value of an afterstate in table k (block at offset o), over the tile that comes next */
static float eg_after_o(int f, uint8_t *a, int k, int o) {
    int n = 16 - k - eg_lift[f], empty = 0;                     /* the last locked tile; tiles in play up to it */
    double sum = 0.0;
    for (int c = 0; c < 16; c++) {
        if (a[c]) continue;
        empty++;
        a[c] = 1; sum += 0.9 * eg_value_o(f, a, k, o);
        a[c] = 2; sum += n >= 2 ? 0.1 * eg_value_o(f, a, k, o) : 0.0;   /* a 4 cannot be in play with one cell */
        a[c] = 0;
    }
    return empty ? (float)(sum / empty) : 0.0f;
}
static float eg_after(int f, uint8_t *a, int k) { return eg_after_o(f, a, k, 0); }

/* A wobble family's block on the turned board t (the rows above already checked): the smallest offset whose block
 * holds the locked tiles, the last one itself (*won = 0) or merged into (*won = 1); -1 if none. */
static int eg_block(int f, const uint8_t *t, int k, int *won) {
    const int *P = eg_path[f];
    int rs = eg_rowstart(k), L = k - rs, g = eg_lift[f], n = 16 - k - g;
    *won = 0;
    for (int o = 0; o < eg_noff[f][k]; o++) {
        int m = 1;
        for (int i = 0; i < L - 1 && m; i++) if (t[P[rs + o + i]] != 15 - (rs + i) - g) m = 0;
        if (!m) continue;
        int last = t[P[rs + o + L - 1]];
        if (last == n) return o;
        if (last == n + 1) { *won = 1; return o; }
    }
    return -1;
}

/* -1: the move is not allowed; 2: it wins; else 0 and *a holds the afterstate */
static int eg_try(int f, const uint8_t *b, int k, int d, uint8_t *a) {
    int n = 16 - k;
    const int *P = eg_path[f];
    if (!eg_move(b, d, a)) return -1;
    for (int i = 0; i < k - 1; i++) if (a[P[i]] != 15 - i) return -1;
    if (a[P[k - 1]] == n + 1) return 2;                          /* merged into the last locked tile */
    if (a[P[k - 1]] != n) return -1;
    if (!eg_fits(f, a, k)) return -1;
    return 0;
}

/* a table built in advance: the value of position b with the block at offset o (0 unless wobble) */
static float eg_value_o(int f, const uint8_t *b, int k, int o) {
    if (!eg_pre[f][k]) return o ? 0.0f : eg_value(f, b, k);
    const int *P = eg_path[f];
    const uint8_t *F = eg_free[f][k][o];
    int n = 16 - k, r = 0;
    for (int j = 0; j < n; j++) r += eg_units(b[P[F[j]]]);
    uint64_t q = (uint64_t)o * eg_psize[f][k] + eg_offs[f][k][r];
    for (int j = 0; j < n; j++) {
        int v = b[P[F[j]]];
        q += eg_rank[f][k][j][(size_t)r * (eg_tcap[f][k][j] + 1) + v];
        r -= eg_units(v);
    }
    return (float)eg_pre[f][k][q] * (1.0f / 65535.0f);
}

static float eg_value(int f, const uint8_t *b, int k) {
    int n = 16 - k;
    if (k >= 16) return 1.0f;
    if (eg_pre[f][k]) return eg_value_o(f, b, k, 0);
    if (f) return 0.0f;                                          /* only the snake is solved on demand */
    uint64_t idx = eg_index(b, k), slot = 0;
    if (eg_alloc(k) != 0) return 0.0f;
    if (eg_dense[k]) { if (eg_dense[k][idx] >= 0.0f) return eg_dense[k][idx]; }
    else if (eg_w32[k]) {
        int found; uint64_t i = eg_w32_slot(k, idx, &found);
        if (found) return (float)(eg_w32[k][i] & 0xFFFF) * (1.0f / 65535.0f);
    } else {
        slot = eg_slot(k, idx);
        if (eg_khi[k][slot] != 0xFF) return (float)eg_val[k][slot] * (1.0f / 65535.0f);
    }
    float best = 0.0f;
    for (int d = 0; d < 4; d++) {
        uint8_t a[16];
        int r = eg_try(0, b, k, d, a);
        if (r < 0) continue;
        if (r == 2) { best = 1.0f; break; }
        float v = eg_after(0, a, k);
        if (v > best) best = v;
    }
    if (k < 15 && b[EG_SNAKE[k]] == n - 1) {                   /* the next tile of the ladder is in place: lock it */
        if (eg_fits(0, b, k + 1)) { float w = eg_value(0, b, k + 1); if (w > best) best = w; }
    }
    if (eg_dense[k]) eg_dense[k][idx] = best;
    else if (eg_w32[k]) {
        int found; uint64_t i = eg_w32_slot(k, idx, &found);    /* again: the map may have changed in the recursion */
        uint16_t q16 = (uint16_t)(best * 65535.0f + 0.5f);
        if (i != UINT64_MAX && !found && eg_used[k] * 10 < eg_cap[k] * 8) {
            eg_w32[k][i] = eg_w32_word(k, idx, i, q16);
            eg_used[k]++;
            best = (float)q16 * (1.0f / 65535.0f);
        } else if (found) best = (float)(eg_w32[k][i] & 0xFFFF) * (1.0f / 65535.0f);
        else eg_full = 1;
    } else if (eg_used[k] * 10 < eg_cap[k] * 8) {
        slot = eg_slot(k, idx);                                 /* the map may have changed during the recursion */
        eg_klo[k][slot] = (uint32_t)idx; eg_khi[k][slot] = (uint8_t)(idx >> 32);
        eg_val[k][slot] = (uint16_t)(best * 65535.0f + 0.5f);
        eg_used[k]++;
        best = (float)eg_val[k][slot] * (1.0f / 65535.0f);
    } else eg_full = 1;
    return best;
}

/* Turns the board by symmetry s for family f into o and returns how many tiles lie in place along the path (kmax).
 * In place: from the corner on, each tile is either the table's own tile there (32768 >> i on the i-th cell) or a
 * "boulder", a larger tile than that, smaller than the one before it. Boulders come first (a larger tile cannot
 * follow a table tile) and play exactly like the table's tiles: they never move and nothing in play can merge
 * with them. So after a 65536, or a 65536 and a 32768, the ladder still being built is played with the same
 * tables, and a merge into the last locked tile collapses the ladder up to the first boulder, which makes the
 * tile the game is building. *nb = the number of boulders (the corner counts when it is above 32768); real[i]
 * keeps the tiles of the first kmax cells as they are, and o holds the table's tiles there. Tables k <= nb are
 * not usable (their last locked tile would be a boulder). */
static int eg_orient(int f, const uint8_t *c, int s, uint8_t *o, uint8_t *real, int *nb) {
    const int *P = eg_path[f];
    for (int i = 0; i < 16; i++) o[i] = c[sym_cell(i, s)];
    int kmax = 0, prev = 255;
    *nb = 0;
    while (kmax < 15) {
        int v = o[P[kmax]], want = 15 - kmax - eg_lift[f];
        if (v == want) { }                                         /* the table's tile */
        else if (v > want && v < prev && *nb == kmax) (*nb)++;     /* a boulder (only before the table's tiles) */
        else break;
        real[kmax] = (uint8_t)v;
        prev = v;
        o[P[kmax]] = (uint8_t)want;
        kmax++;
    }
    if (kmax > eg_kvalid[f]) kmax = eg_kvalid[f];
    return kmax;
}

/* Whether the turned board o is a position of family f's table k (which exists, with its caps fitting). */
static int eg_usable(int f, const uint8_t *o, int k) {
    if (k < EG_MIN || k > eg_kvalid[f] || (f && !eg_pre[f][k])) return 0;
    eg_caps_default();
    return eg_fits(f, o, k);
}

/* The largest k (at least kmin) for which some orientation of the board is a position of a table of a family in
 * fmask (bit f = family f), or 0. */
static int eg_position(board_t board, int kmin, unsigned fmask) {
    uint8_t c[16], o[16], real[16];
    int nb, best = 0;
    for (int i = 0; i < 16; i++) c[i] = (uint8_t)cell(board, i);
    for (int f = 0; f < eg_nfam; f++) {
        if (!((fmask >> f) & 1)) continue;
        for (int s = 0; s < 8; s++) {
            int kmax = eg_orient(f, c, s, o, real, &nb);
            for (int k = kmax; k >= kmin && k > nb && k > best; k--) if (eg_usable(f, o, k)) { best = k; break; }
        }
    }
    return best;
}

/* The table's move for this board, or -1 when no orientation of it is a table position with kmin or more locked
 * tiles and a chance above zero. Works on the board as it is (before any downgrading).
 * The corner tile only has to be the largest: a 65536 there with 16384, 8192, ... after it plays exactly like a
 * 32768 there (locked tiles never move or merge in the table), so the same tables serve the game after the first
 * 65536, where winning means making the 32768 beside it. */
static int eg_choose(board_t board, int kmin, int *held_out) {
    uint8_t c[16];
    for (int i = 0; i < 16; i++) c[i] = (uint8_t)cell(board, i);
    int best_dir = -1, held = 0; float best_v = 0.0f;
    /* every formation, orientation and table the board is a position of: the move with the best chance. A smaller
     * table allows moves a larger one forbids (it may lock the next tile later), but its caps may forbid moves the
     * larger one allows, so neither dominates: all are tried.
     * Lifts are tried from 0 up, and a higher lift only when no table of a lower one holds the board: a lift-g table's
     * chance is that of a nearer goal (filling the gap), not comparable with a lower lift's. On a whole ladder with
     * a small tile after it, the lift-1 tables read the ladder as boulders and would play for the next tile alone. */
    int gmax = 0;
    for (int f = 0; f < eg_nfam; f++) if (eg_lift[f] > gmax) gmax = eg_lift[f];
    for (int g = 0; g <= gmax && !held; g++)
    for (int f = 0; f < eg_nfam; f++)
    for (int s = 0; s < 8; s++) {
        if (eg_lift[f] != g) break;
        uint8_t o[16], real[16];                                /* the board turned or mirrored */
        int nb, kmax = eg_orient(f, c, s, o, real, &nb);
        const int *P = eg_path[f];
        int k0 = kmin > EG_MIN ? kmin : EG_MIN;
        if (k0 <= nb) k0 = nb + 1;
        const int wob = eg_wob[f];
        for (int k = k0; k <= (wob ? eg_kvalid[f] : kmax); k++) {
        if (wob) {                                              /* rows above in place, the block anywhere on its row */
            int won, ob, rs = eg_rowstart(k);
            if (kmax < rs || nb > rs || !eg_pre[f][k]) continue;
            if ((ob = eg_block(f, o, k, &won)) < 0 || won || !eg_fits_o(f, o, k, ob)) continue;
        } else if (!eg_usable(f, o, k)) continue;
        held = 1;
        for (int d = 0; d < 4; d++) {                           /* each move, made on the real board */
            int r;
            board_t after = do_move(board, d, &r);
            if (after == board) continue;
            uint8_t a[16], t[16];
            for (int i = 0; i < 16; i++) a[i] = (uint8_t)cell(after, i);
            for (int i = 0; i < 16; i++) t[i] = a[sym_cell(i, s)];
            int ok2 = 1;
            for (int i = 0; i < nb && ok2; i++) {               /* boulders stay as they are, then read as the table's */
                if (t[P[i]] != real[i]) ok2 = 0;
                t[P[i]] = (uint8_t)(15 - i - g);
            }
            if (!ok2) continue;                                 /* the same tests as eg_try, on the turned afterstate */
            float v;
            if (wob) {
                int rs = eg_rowstart(k), won, ob2;
                for (int i = 0; i < rs && ok2; i++) if (t[P[i]] != 15 - i - g) ok2 = 0;
                if (!ok2 || (ob2 = eg_block(f, t, k, &won)) < 0) continue;
                if (won) {
                    if (ob2) continue;                          /* merged into away from home: not counted */
                    v = 1.0f;
                } else {
                    if (!eg_fits_o(f, t, k, ob2)) continue;
                    v = eg_after_o(f, t, k, ob2);
                }
                if (v > best_v) { best_v = v; best_dir = d; }
                continue;
            }
            for (int i = 0; i < k - 1 && ok2; i++) if (t[P[i]] != 15 - i - g) ok2 = 0;
            if (!ok2) continue;
            if (t[P[k - 1]] == 17 - k - g) v = 1.0f;
            else {
                if (t[P[k - 1]] != 16 - k - g || !eg_fits(f, t, k)) continue;
                if (eg_pre[f][k]) v = eg_after(f, t, k);        /* read-only: no lock */
                else {
                    pthread_mutex_lock(&eg_lock);
                    v = eg_after(f, t, k);
                    pthread_mutex_unlock(&eg_lock);
                }
            }
            if (v > best_v) { best_v = v; best_dir = d; }
        }
        }
    }
    if (held_out) *held_out = held;
    return best_dir;
}

/* ------------------------------------------------------------ block tier --- */
/* Block-tier tables built in advance (block_build.c, examples/build_endgame.py --block; the rules are written out
 * at the top of block_build.c). Shape b6: the 2x3 block in the corner (r0c0-r0c2, r1c0-r1c2) holds any merge-free
 * tiles; anchor a = the smallest of its second row; the free cells hold tiles under caps relative to a; the
 * table's goal is a set-up of a tile of rank a beside the block. Shape b5: three on row 0, two on row 1 at the
 * left; anchor a = min(r1c1, r0c2); goal: a tile of rank a-1 at r1c2 with material for its twin. One table per
 * shape and a, indexed by the free cells only (the block's values never matter: nothing merges with it); a table
 * serves every block whose anchor is a or more (the largest loaded table not above the anchor is used).
 * The tier (best_move) plays only boards no ladder table holds: of the regular (orientation, shape) readings
 * whose free tiles fit and which are not already a goal, the one with the largest table anchor (then b6 before
 * b5, then the first orientation) plays its best move, the move made on the real board; if no move has a chance
 * above the shape's block_min (default 0) the next reading is tried, then the network search. Chances are never
 * compared across readings. Options (net_t, all off by default): block_min per shape; block_b5_first (every b5
 * reading first, then b6; by anchor within a shape); block_far (blk_reach); block_step (a reading whose best chance
 * is at most this is read in the next smaller loaded table, while the board fits its caps: b6 a11 on boards with
 * nothing toward a 1024 has chance ~3e-4 and plays for it; stage-F games then died in ~100 moves, 0 of 6,556).
 * Formats (block_build.c): u16 tables hold values, the best move is found over the afterstates (blk_after); mv8
 * tables (1 byte) hold each position's best move and a 6-bit value, read once a reading: the same moves as the
 * u16 table's (up to the order among equal chances), the value only for block_min. */
#define BLK_AMIN 4
#define BLK_AMAX 15
static const int blk_nblock[2] = {6, 5}, blk_nfree[2] = {10, 11};
static const uint8_t blk_block[2][6] = {{0, 1, 2, 4, 5, 6}, {0, 1, 2, 4, 5}};
static const uint8_t blk_free[2][11] = {{3, 7, 8, 9, 10, 11, 12, 13, 14, 15}, {3, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}};
static const uint8_t blk_drop[2][11] = {{1, 2, 1, 2, 3, 3, 3, 3, 3, 3}, {2, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3}};
static const char *blk_name[2] = {"b6", "b5"};
static void *blk_map[2][BLK_AMAX + 1];
static int blk_fmt[2][BLK_AMAX + 1];                      /* 0 u16, 1 mv8 */
static uint64_t *blk_offs[2][BLK_AMAX + 1], *blk_rank[2][BLK_AMAX + 1][11], blk_bytes[2][BLK_AMAX + 1];
static long blk_count;                                    /* moves the tier chose (all threads) */

/* the anchor of the block on board b (in the shape's frame), or 0 if the block is not regular */
static int blk_anchor(int sh, const uint8_t *b, int loose) {
    if (!b[0] || !b[1] || b[0] == b[1] || b[1] == b[2] || b[0] == b[4] || b[1] == b[5]) return 0;
    if (sh == 0) {
        if (b[4] == b[5] || b[5] == b[6] || (loose ? b[2] == b[6] : b[2] <= b[6])) return 0;
        int a = b[4] < b[5] ? b[4] : b[5];
        a = a < b[6] ? a : b[6];
        return loose && b[2] < a ? 0 : a;   /* loose: r0c2 may sit below r1c2 while r0c3 (cap a-1) cannot reach it */
    }
    if (b[5] == b[2] || b[4] <= b[5]) return 0;
    return b[5] < b[2] ? b[5] : b[2];
}

/* The largest table anchor that soundly holds the block on board b (0: not regular). A table of anchor A assumes
 * that no free tile ever merges with a block tile: every free cell's cap A - drop must stay below each block tile
 * the cell can reach (its neighbour, or the first block tile along a row or column through empty free cells).
 * b6: r0c3 (cap A-1) reaches r0c2, r1c3 (A-2) r1c2, r2c0 (A-1) r1c0, r2c1 (A-2) r1c1, r2c2 (A-3) r1c2; the rest
 * are dominated (row 3 caps below row 2's), so A <= min(r1c0, r1c1 + 1, r1c2 + 1) (r0c2 > r1c2 already): one
 * above the anchor when the smallest second-row tile is not at r1c0. b5: r1c2 (cap A-1) touches both r1c1 and
 * r0c2, so A <= min(r1c1, r0c2) = the anchor: no larger table is ever sound. Under the bound the game on the free
 * cells is the table's game exactly, so the value read is the true chance of that table's (farther) goal. */
static int blk_reach(int sh, const uint8_t *b, int loose) {
    int a = blk_anchor(sh, b, loose);
    if (sh || !a) return a;
    int r = b[4];
    if (b[5] + 1 < r) r = b[5] + 1;
    if (b[6] + 1 < r) r = b[6] + 1;
    if (b[2] < r) r = b[2];                                 /* r0c3 (cap A-1) reaches r0c2 (only binds when loose) */
    return r;
}

static int blk_goal(int sh, const uint8_t *b, int a) {
    if (sh == 0) {
        int x = a - 1, y = a - 2, z = a - 3;
        return (b[8] == x && b[9] == y && ((b[10] == z && (b[14] == z || b[11] == z)) ||
                                           (b[13] == z && (b[12] == z || b[14] == z)))) ||
               (b[3] == x && b[7] == y && b[11] == z && (b[10] == z || b[15] == z));
    }
    int t = a - 1;
    return b[6] == t && ((b[7] == t - 1 && (b[3] == t - 1 || b[11] == t - 1)) ||
                         (b[3] == t - 1 && b[7] == t - 2 && b[11] == t - 2) ||
                         (b[10] == t - 1 && (b[9] == t - 1 || b[14] == t - 1 || b[11] == t - 1)));
}

static inline int blk_fits(int sh, const uint8_t *b, int a) {
    for (int j = 0; j < blk_nfree[sh]; j++) if (b[blk_free[sh][j]] > a - blk_drop[sh][j]) return 0;
    return 1;
}

static inline uint64_t blk_index(int sh, int a, const uint8_t *b) {
    const uint8_t *F = blk_free[sh];
    int n = blk_nfree[sh], r = 0;
    for (int j = 0; j < n; j++) r += eg_units(b[F[j]]);
    uint64_t q = blk_offs[sh][a][r];
    for (int j = 0; j < n; j++) {
        int v = b[F[j]];
        q += blk_rank[sh][a][j][(size_t)r * (a - blk_drop[sh][j] + 1) + v];
        r -= eg_units(v);
    }
    return q;
}

static inline float blk_get(int sh, int a, const uint8_t *b) {
    return (float)((const uint16_t *)blk_map[sh][a])[blk_index(sh, a, b)] * (1.0f / 65535.0f);
}

/* mv8: the 6-bit value code q of an entry, read back as (q / 63)^2 */
static inline float blk_value6(int q) { return (float)(q * q) * (1.0f / 3969.0f); }

/* the real move of a move d made in orientation s's frame (0 up, 1 right, 2 down, 3 left) */
static int blk_real_dir(int d, int s) {
    static const int8_t from[4] = {4, 0, 0, 1}, to[4] = {0, 1, 4, 0};
    int delta = sym_cell(to[d], s) - sym_cell(from[d], s);
    return delta == -4 ? 0 : delta == 1 ? 1 : delta == 4 ? 2 : 3;
}

/* the chance of an afterstate t (shape's frame, free tiles within the caps, not a goal): over the new tile */
static float blk_after(int sh, int a, uint8_t *t) {
    double sum = 0.0;
    int empty = 0;
    for (int j = 0; j < blk_nfree[sh]; j++) {
        int c = blk_free[sh][j], cap = a - blk_drop[sh][j];
        if (t[c]) continue;
        empty++;
        t[c] = 1; if (cap >= 1) sum += 0.9 * blk_get(sh, a, t);
        t[c] = 2; if (cap >= 2) sum += 0.1 * blk_get(sh, a, t);   /* a new tile above its cap: lost */
        t[c] = 0;
    }
    return empty ? (float)(sum / empty) : 0.0f;
}

static int blk_table(int sh, int a) {                      /* the largest loaded table not above anchor a, or 0 */
    for (a = a > BLK_AMAX ? BLK_AMAX : a; a >= BLK_AMIN; a--) if (blk_map[sh][a]) return a;
    return 0;
}

/* The best move of reading (shape sh, orientation s) in table a on the real board (c its cells), its chance in
 * *v (0 and -1 if no move keeps the block and the caps) */
static int blk_best(board_t board, const uint8_t *c, int sh, int s, int a, float *v) {
    int best_dir = -1;
    float best_v = 0.0f;
    if (blk_fmt[sh][a]) {                                        /* mv8: the stored move, made on the real board */
        uint8_t o[16];
        for (int i = 0; i < 16; i++) o[i] = c[sym_cell(i, s)];
        uint8_t e = ((const uint8_t *)blk_map[sh][a])[blk_index(sh, a, o)];
        int r, d = blk_real_dir(e & 3, s);
        if (e >> 2 && do_move(board, d, &r) != board) { best_dir = d; best_v = blk_value6(e >> 2); }
    }
    for (int d = 0; d < 4 && !blk_fmt[sh][a]; d++) {             /* u16: each move, made on the real board */
        int r;
        board_t after = do_move(board, d, &r);
        if (after == board) continue;
        uint8_t t[16];
        for (int i = 0; i < 16; i++) t[i] = (uint8_t)cell(after, sym_cell(i, s));
        int ok = 1;
        for (int i = 0; i < blk_nblock[sh] && ok; i++) {
            int b = blk_block[sh][i];
            if (t[b] != c[sym_cell(b, s)]) ok = 0;              /* the block stays where it is */
        }
        if (!ok || !blk_fits(sh, t, a)) continue;
        float w = blk_goal(sh, t, a) ? 1.0f : blk_after(sh, a, t);
        if (w > best_v) { best_v = w; best_dir = d; }
    }
    *v = best_v;
    return best_dir;
}

static int blk_choose(const net_t *n, board_t board) {
    uint8_t c[16];
    for (int i = 0; i < 16; i++) c[i] = (uint8_t)cell(board, i);
    int key[16], nc = 0;                                    /* readings, best first: (BLK_AMAX - a, shape, s) */
    for (int s = 0; s < 8; s++) {
        const uint8_t *S = SYM_CELL[s];
        uint8_t b0 = c[S[0]], b1 = c[S[1]];                 /* blk_anchor's first test, which both shapes share */
        if (!b0 || !b1 || b0 == b1 || b1 == c[S[2]] || b0 == c[S[4]] || b1 == c[S[5]]) continue;
        uint8_t o[16];
        for (int i = 0; i < 16; i++) o[i] = c[S[i]];
        for (int sh = 0; sh < 2; sh++) {
            int own = blk_anchor(sh, o, n->block_loose), a = blk_table(sh, n->block_far ? blk_reach(sh, o, n->block_loose) : own);
            if (!a || !blk_fits(sh, o, a) || blk_goal(sh, o, a)) continue;
            if (n->block_far == 2 && a > own && (!blk_fits(sh, o, own) || blk_goal(sh, o, own))) continue;
            int k = ((n->block_b5_first ? 1 - sh : 0) << 12) | ((BLK_AMAX - a) << 8) | (sh << 4) | s, i = nc++;
            while (i > 0 && key[i - 1] > k) { key[i] = key[i - 1]; i--; }
            key[i] = k;
        }
    }
    for (int q = 0; q < nc; q++) {
        int a = BLK_AMAX - ((key[q] >> 8) & 15), sh = (key[q] >> 4) & 15, s = key[q] & 15;
        float best_v;
        int best_dir = blk_best(board, c, sh, s, a, &best_v);
        if (n->block_step > 0.0f && best_v <= n->block_step) {   /* a hopeless goal: a nearer one, same reading */
            uint8_t o[16];
            for (int i = 0; i < 16; i++) o[i] = c[sym_cell(i, s)];
            for (int b = blk_table(sh, a - 1); b; b = blk_table(sh, b - 1)) {
                if (!blk_fits(sh, o, b)) break;                   /* caps only shrink below */
                if (blk_goal(sh, o, b)) { best_dir = -1; break; } /* at the nearer goal: the reading gives way */
                float v;
                int d = blk_best(board, c, sh, s, b, &v);
                if (d >= 0 && v > n->block_step) { best_dir = d; best_v = v; break; }
            }
        }
        if (best_dir >= 0 && best_v > n->block_min[sh]) {
            __atomic_fetch_add(&blk_count, 1, __ATOMIC_RELAXED);
            return best_dir;
        }
    }
    return -1;
}

/* From each start board, play until the board is a table position with k or more locked tiles (reached = 1) or
 * the game is lost (0), with the network's settings (search depth, downgrading; tables are not used). For
 * measuring how often a player gets to the tables. Game i draws its tiles from game_seed(seed, i). */
static int best_move(search_ctx_t *c, board_t b, int depth);

typedef struct {
    net_t *net;
    int depth, k;
    unsigned fmask;
    long *next, n;
    uint64_t seed;
    const board_t *starts;
    int32_t *reached, *moves;
    uint64_t *at;                 /* the board where each game stopped (lo, hi), or NULL */
} reach_job_t;

static void *reach_worker(void *arg) {
    reach_job_t *j = (reach_job_t *)arg;
    search_ctx_t *c = ctx_create(j->net, 0.0);
    for (;;) {
        long g = __atomic_fetch_add(j->next, 1, __ATOMIC_RELAXED);
        if (g >= j->n) break;
        uint64_t rng = game_seed(j->seed, g);
        board_t b = j->starts[g];
        int32_t mv = 0, got = 0;
        ctx_new_game(c);
        for (;;) {
            if (eg_position(b, j->k, j->fmask)) { got = 1; break; }
            int d = best_move(c, b, j->depth);
            if (d < 0) break;
            int r;
            b = spawn(do_move(b, d, &r), &rng);
            mv++;
        }
        j->reached[g] = got;
        j->moves[g] = mv;
        if (j->at) { j->at[2 * g] = lo64(b); j->at[2 * g + 1] = hi64(b); }
    }
    ctx_free(c);
    return NULL;
}

/* fmask: which formations count (bit f = family f; family 0 = the snake, also without tables) */
void nt_reach(void *p, const uint64_t *starts_lohi, long n, int k, unsigned fmask, int depth, int threads,
              uint64_t seed, int32_t *reached, int32_t *moves, uint64_t *at) {
    net_t *net = (net_t *)p;
    long nn = n;
    board_t *starts = unpack_boards(starts_lohi, &nn);
    int keep = net->endgame;
    net->endgame = 0;                                       /* the point is to see how the network gets there */
    long next = 0;
    reach_job_t job = {net, depth, k, fmask, &next, nn, seed, starts, reached, moves, at};
    run_workers(reach_worker, &job, threads);
    net->endgame = keep;
    free(starts);
}

/* From each start board, play to the end with the network's settings (search depth, downgrading, endgame tables):
 * the largest tile reached, the points scored from the start and the moves. For measuring the end of the game
 * many times from late boards instead of whole games. Game i draws its tiles from game_seed(seed, i). */
typedef struct {
    net_t *net;
    int depth;
    long *next, n;
    uint64_t seed;
    const board_t *starts;
    int32_t *maxtile, *moves;
    int64_t *score;
    uint32_t *seen;
    /* trace (nt_play_boards_trace; NULL otherwise): every `every`-th board of game g, at most cap, in
     * tr[(g * cap + i) * 2 ..]; tr_n[g] boards kept; entry_mv[g] the move at which the board first is a table
     * position with 5 or more locked tiles of a formation without lift or wobble (-1: never), entry[2g..] that board;
     * rung4_mv[g] the first move with the snake's first four rungs in place (finished tiles above as boulders). */
    int every, cap;
    uint64_t *tr, *entry;
    int32_t *tr_n, *entry_mv, *rung4_mv;
    int64_t stop_scale;           /* nt_play_boards_stop: a game ends once its tile set (board_scale) reaches this (0 = never) */
    double *secs;                 /* ... and each game's CPU time on its thread, in seconds (or NULL) */
    uint64_t *end;                /* ... and each game's last board (lo, hi), or NULL */
} from_job_t;

static double thread_seconds(void) {
    struct timespec t;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

static int rungs_in_place(board_t b) {                      /* the snake's rungs in place, best orientation */
    uint8_t c[16], o[16], real[16];
    int nb, best = 0;
    for (int i = 0; i < 16; i++) c[i] = (uint8_t)cell(b, i);
    for (int s = 0; s < 8; s++) { int k = eg_orient(0, c, s, o, real, &nb); if (k > best) best = k; }
    return best;
}

static void *from_worker(void *arg) {
    from_job_t *j = (from_job_t *)arg;
    search_ctx_t *c = ctx_create(j->net, 0.0);
    for (;;) {
        long g = __atomic_fetch_add(j->next, 1, __ATOMIC_RELAXED);
        if (g >= j->n) break;
        uint64_t rng = game_seed(j->seed, g);
        board_t b = j->starts[g];
        int64_t sc = 0;
        int32_t mv = 0;
        uint32_t seen = 0;
        int32_t kept = 0, emv = -1, r4 = -1;
        unsigned plain = 0;
        for (int f = 0; f < eg_nfam; f++) if (!eg_lift[f] && !eg_wob[f]) plain |= 1u << f;
        double t0 = j->secs ? thread_seconds() : 0.0;
        ctx_new_game(c);
        for (;;) {
            for (int i = 0; i < 16; i++) seen |= 1u << cell(b, i);
            if (j->stop_scale && board_scale(b) >= j->stop_scale) break;
            if (j->tr) {
                if (mv % j->every == 0 && kept < j->cap) {
                    j->tr[((size_t)g * j->cap + kept) * 2] = lo64(b);
                    j->tr[((size_t)g * j->cap + kept) * 2 + 1] = hi64(b);
                    kept++;
                }
                if (r4 < 0 && rungs_in_place(b) >= 4) r4 = mv;
                if (emv < 0 && eg_position(b, 5, plain)) {
                    emv = mv; j->entry[2 * g] = lo64(b); j->entry[2 * g + 1] = hi64(b);
                }
            }
            int d = best_move(c, b, j->depth);
            if (d < 0) break;
            int r;
            b = spawn(do_move(b, d, &r), &rng);
            sc += r;
            mv++;
        }
        if (j->seen) j->seen[g] = seen;
        if (j->tr) { j->tr_n[g] = kept; j->entry_mv[g] = emv; j->rung4_mv[g] = r4; }
        j->maxtile[g] = max_exp(b) ? 1 << max_exp(b) : 0;
        j->score[g] = sc;
        j->moves[g] = mv;
        if (j->secs) j->secs[g] = thread_seconds() - t0;
        if (j->end) { j->end[2 * g] = lo64(b); j->end[2 * g + 1] = hi64(b); }
    }
    ctx_free(c);
    return NULL;
}

/* seen (may be NULL): bit e set when a tile 2^e was on the board at some point of the game */
void nt_play_boards(void *p, const uint64_t *starts_lohi, long n, int depth, int threads, uint64_t seed,
                    int32_t *maxtile, int64_t *score, int32_t *moves, uint32_t *seen) {
    net_t *net = (net_t *)p;
    long nn = n, next = 0;
    board_t *starts = unpack_boards(starts_lohi, &nn);
    from_job_t job = {net, depth, &next, nn, seed, starts, maxtile, moves, score, seen, 0, 0, NULL, NULL, NULL, NULL, NULL};
    run_workers(from_worker, &job, threads);
    free(starts);
}

/* nt_play_boards, but a game ends as soon as its tile set (board_scale) reaches stop_scale (0 = never; for one leg of
 * the late game: 65536 = holds a 65536 or larger, 98304 = a 65536 and a 32768), secs (may be NULL) gets each game's
 * CPU time on its thread and end (may be NULL) each game's last board (lo, hi). */
void nt_play_boards_stop(void *p, const uint64_t *starts_lohi, long n, int depth, int threads, uint64_t seed,
                         int64_t stop_scale, int32_t *maxtile, int64_t *score, int32_t *moves, uint32_t *seen,
                         double *secs, uint64_t *end) {
    net_t *net = (net_t *)p;
    long nn = n, next = 0;
    board_t *starts = unpack_boards(starts_lohi, &nn);
    from_job_t job = {net, depth, &next, nn, seed, starts, maxtile, moves, score, seen, 0, 0, NULL, NULL, NULL, NULL, NULL,
                      stop_scale > 0 ? stop_scale : 0, secs, end};
    run_workers(from_worker, &job, threads);
    free(starts);
}

/* nt_play_boards with a trace (see from_job_t): tr holds n * cap boards (lo, hi), entry n boards. */
void nt_play_boards_trace(void *p, const uint64_t *starts_lohi, long n, int depth, int threads, uint64_t seed,
                          int32_t *maxtile, int64_t *score, int32_t *moves, uint32_t *seen, int every, int cap,
                          uint64_t *tr, int32_t *tr_n, uint64_t *entry, int32_t *entry_mv, int32_t *rung4_mv) {
    net_t *net = (net_t *)p;
    long nn = n, next = 0;
    board_t *starts = unpack_boards(starts_lohi, &nn);
    from_job_t job = {net, depth, &next, nn, seed, starts, maxtile, moves, score, seen,
                      every < 1 ? 1 : every, cap, tr, entry, tr_n, entry_mv, rung4_mv};
    run_workers(from_worker, &job, threads);
    free(starts);
}

/* Use tables built in advance (endgame_build.c): <dir>/k<k>.u16 for k = kmin .. 15, 2-byte values, along the
 * formation `path` (16 cells; NULL = the snake), with the tile on the j-th free cell of the path capped at
 * 2^(n - drops[j]) (the last drop repeats; never below 4, never above n) in tables with at most kcap locked tiles;
 * larger k uncapped. Maps the files read-only. The snake's tables are family 0 (below kmin they stay on demand and
 * step into these ones); another path becomes a new family, used only where its tables exist. Returns the family,
 * or -1 (nothing changed) if a file is missing or the wrong size, the family is already loaded or there is no room.
 * Call before any play. */
static int eg_family_loaded(int f) { for (int k = EG_MIN; k <= 15; k++) if (eg_pre[f][k]) return 1; return 0; }
int nt_endgame_load_wobble(const char *dir, int kmin, const int *drops, int ndrops, int kcap, const int *path,
                           int lift, int wob) {
    if (kmin < EG_MIN || kmin > 15 || ndrops < 0 || ndrops > 16 || lift < 0 || lift > 8) return -1;
    if (!path) path = eg_path[0];
    wob = wob != 0;
    int fam = 0;
    if (lift || wob || memcmp(path, eg_path[0], sizeof eg_path[0]) != 0) {   /* family 0: the plain snake */
        for (fam = 1; fam < eg_nfam; fam++)
            if (memcmp(path, eg_path[fam], sizeof eg_path[0]) == 0 && eg_lift[fam] == lift && eg_wob[fam] == wob) break;
        if (fam == EG_FAM) return -1;
        unsigned seen = 0;                                       /* a path must hold every cell once */
        for (int i = 0; i < 16; i++) { if (path[i] < 0 || path[i] > 15) return -1; seen |= 1u << path[i]; }
        if (seen != 0xFFFF) return -1;
        for (int i = 0; wob && i < 16; i++)                      /* wobble: rows run along the path */
            if (path[i] / 4 != i / 4 || (i % 4 && abs(path[i] - path[i - 1]) != 1)) return -1;
    }
    if (eg_family_loaded(fam)) return -1;
    eg_caps_default();
    int caps[16][16];
    uint64_t *offs[16] = {0}, *rank[16][16] = {{0}}, size[16];
    uint16_t *maps[16] = {0};
    uint64_t noff[16];
    int ok = 1;
    const int kend = 15 - lift;                                /* the last locked tile is at least a 2 */
    if (kmin > kend) return -1;
    for (int k = kmin; k <= kend && ok; k++) {
        int n = 16 - k, top = n - lift, S = 0;                  /* n cells in play, tiles up to 2^top */
        for (int j = 0; j < n; j++) {
            int d = ndrops && k <= kcap ? drops[j < ndrops ? j : ndrops - 1] : 0, c = top - d;
            if (c < 2) c = 2;
            if (c > top) c = top;
            caps[k][j] = c; S += eg_units(c);
        }
        uint64_t *cnt = (uint64_t *)calloc((size_t)(n + 1) * (S + 1), sizeof(uint64_t));   /* cells j.. with r units */
        offs[k] = (uint64_t *)malloc((size_t)(S + 2) * sizeof(uint64_t));
        if (!cnt || !offs[k]) { free(cnt); ok = 0; break; }
        cnt[(size_t)n * (S + 1)] = 1;
        for (int j = n - 1; j >= 0; j--)
            for (int r = 0; r <= S; r++) {
                uint64_t t = 0;
                for (int e = 0; e <= caps[k][j] && eg_units(e) <= r; e++) t += cnt[(size_t)(j + 1) * (S + 1) + r - eg_units(e)];
                cnt[(size_t)j * (S + 1) + r] = t;
            }
        offs[k][0] = 0;
        for (int r = 0; r <= S; r++) offs[k][r + 1] = offs[k][r] + cnt[r];
        size[k] = offs[k][S + 1];
        for (int j = 0; j < n && ok; j++) {
            int C = caps[k][j] + 1;
            rank[k][j] = (uint64_t *)malloc((size_t)(S + 1) * C * sizeof(uint64_t));
            if (!rank[k][j]) { ok = 0; break; }
            for (int r = 0; r <= S; r++) {
                uint64_t acc = 0;
                for (int v = 0; v < C; v++) {
                    rank[k][j][(size_t)r * C + v] = acc;
                    if (eg_units(v) <= r) acc += cnt[(size_t)(j + 1) * (S + 1) + r - eg_units(v)];
                }
            }
        }
        free(cnt);
        if (!ok) break;
        char file[4096];
        snprintf(file, sizeof file, "%s/k%d.u16", dir, k);
        noff[k] = wob ? (uint64_t)(4 - (k - eg_rowstart(k)) + 1) : 1;
        FILE *fp = fopen(file, "rb");
        void *m = MAP_FAILED;
        if (fp) {
            fseek(fp, 0, SEEK_END);
            if ((uint64_t)ftell(fp) == size[k] * noff[k] * 2)
                m = mmap(NULL, size[k] * noff[k] * 2, PROT_READ, MAP_SHARED, fileno(fp), 0);
            fclose(fp);
        }
        if (m == MAP_FAILED) { ok = 0; break; }
        madvise(m, size[k] * noff[k] * 2, MADV_RANDOM);
        maps[k] = (uint16_t *)m;
    }
    if (!ok) {
        for (int k = kmin; k <= kend; k++) {
            if (maps[k]) munmap(maps[k], size[k] * noff[k] * 2);
            free(offs[k]);
            for (int j = 0; j < 16; j++) free(rank[k][j]);
        }
        return -1;
    }
    if (fam && fam == eg_nfam) {
        memcpy(eg_path[fam], path, sizeof eg_path[0]);
        eg_lift[fam] = lift;
        eg_wob[fam] = wob;
        eg_free_set(fam, wob);
        eg_kvalid[fam] = eg_chain(path);
        if (eg_kvalid[fam] > 15 - lift) eg_kvalid[fam] = 15 - lift;    /* the last locked tile is at least a 2 */
        eg_nfam++;
    }
    for (int k = kmin; k <= kend; k++) {
        eg_offs[fam][k] = offs[k]; eg_psize[fam][k] = size[k];
        for (int j = 0; j < 16 - k; j++) { eg_tcap[fam][k][j] = caps[k][j]; eg_rank[fam][k][j] = rank[k][j]; }
    }
    for (int k = kmin; k <= kend; k++) eg_pre[fam][k] = maps[k]; /* last: a table is used only once all is set */
    return fam;
}
int nt_endgame_load_family(const char *dir, int kmin, const int *drops, int ndrops, int kcap, const int *path,
                           int lift) {
    return nt_endgame_load_wobble(dir, kmin, drops, ndrops, kcap, path, lift, 0);
}
int nt_endgame_load_path(const char *dir, int kmin, const int *drops, int ndrops, int kcap, const int *path) {
    return nt_endgame_load_family(dir, kmin, drops, ndrops, kcap, path, 0);
}
int nt_endgame_load(const char *dir, int kmin, const int *drops, int ndrops, int kcap) {
    return nt_endgame_load_path(dir, kmin, drops, ndrops, kcap, NULL) < 0 ? -1 : 0;
}
/* The lowest k with a table built in advance for family f, or 0. */
int nt_endgame_loaded_family(int f) {
    if (f < 0 || f >= eg_nfam) return 0;
    for (int k = EG_MIN; k <= 15; k++) if (eg_pre[f][k]) return k;
    return 0;
}
int nt_endgame_loaded(void) { return nt_endgame_loaded_family(0); }
int nt_endgame_families(void) { return eg_nfam; }

/* Size of the maps for tables with 5 to 7 locked tiles, as a power of two (call before the first use). */
void nt_endgame_bits(int bits) { if (bits >= 16 && bits <= 34) eg_bits = bits; }
void nt_set_endgame(void *p, int kmin) { ((net_t *)p)->endgame = kmin < 0 ? 0 : kmin; }
int nt_get_endgame(void *p) { return ((net_t *)p)->endgame; }
/* 1 once any table ran out of room (a map at 80% or an allocation that failed): values may then be floors and play
 * may depend on timing. Evaluations should report it. */
int nt_endgame_full(void) { return eg_full; }
uint64_t nt_endgame_used(int k) { return k >= 0 && k < 16 ? eg_used[k] : 0; }
/* Family f's chance of winning for a board already turned onto its path, or -1 if it is not a position of its
 * table k. For tests. */
float nt_endgame_value_family(uint64_t lo, uint64_t hi, int k, int f) {
    board_t b = mk(lo, hi);
    uint8_t c[16];
    for (int i = 0; i < 16; i++) c[i] = (uint8_t)cell(b, i);
    if (k < EG_MIN || k > 15 || f < 0 || f >= eg_nfam || k > eg_kvalid[f] || (f && !eg_pre[f][k])) return -1.0f;
    eg_caps_default();
    if (eg_wob[f]) {                                            /* the block may sit anywhere on its row */
        int won, o;
        for (int i = 0; i < eg_rowstart(k); i++) if (c[eg_path[f][i]] != 15 - i - eg_lift[f]) return -1.0f;
        if ((o = eg_block(f, c, k, &won)) < 0 || won || !eg_fits_o(f, c, k, o)) return -1.0f;
        return eg_value_o(f, c, k, o);
    }
    for (int i = 0; i < k; i++) if (c[eg_path[f][i]] != 15 - i - eg_lift[f]) return -1.0f;
    if (!eg_fits(f, c, k)) return -1.0f;
    pthread_mutex_lock(&eg_lock);
    float v = eg_value(f, c, k);
    pthread_mutex_unlock(&eg_lock);
    return v;
}
float nt_endgame_value(uint64_t lo, uint64_t hi, int k) { return nt_endgame_value_family(lo, hi, k, 0); }

/* Use the block-tier table of shape sh (0 = b6, 1 = b5) and anchor a: <dir>/<b6|b5>_a<a>.u16 (fmt 0) or .mv8
 * (fmt 1, 1 byte a position), built by block_build.c with the free cells and drops given (they must be the
 * engine's: a check on block.txt). Maps the file read-only. Returns 0, or -1 (nothing changed) if the file is
 * missing or the wrong size, the cells differ or that table is already loaded. Call before any play.
 * nt_block_load: fmt 0. */
int nt_block_load_fmt(const char *dir, int sh, int a, const int *freec, const int *drops, int nfree, int fmt) {
    if (sh < 0 || sh > 1 || a < BLK_AMIN || a > BLK_AMAX || blk_map[sh][a] || nfree != blk_nfree[sh]) return -1;
    if (fmt < 0 || fmt > 1) return -1;
    for (int j = 0; j < nfree; j++) if (freec[j] != blk_free[sh][j] || drops[j] != blk_drop[sh][j]) return -1;
    int n = nfree, caps[11], S = 0;
    for (int j = 0; j < n; j++) { caps[j] = a - blk_drop[sh][j]; S += eg_units(caps[j]); }
    uint64_t *cnt = (uint64_t *)calloc((size_t)(n + 1) * (S + 1), sizeof(uint64_t));   /* cells j.. with r units */
    uint64_t *offs = (uint64_t *)malloc((size_t)(S + 2) * sizeof(uint64_t)), *rank[11] = {0};
    int ok = cnt && offs;
    if (ok) {
        cnt[(size_t)n * (S + 1)] = 1;
        for (int j = n - 1; j >= 0; j--)
            for (int r = 0; r <= S; r++) {
                uint64_t t = 0;
                for (int e = 0; e <= caps[j] && eg_units(e) <= r; e++) t += cnt[(size_t)(j + 1) * (S + 1) + r - eg_units(e)];
                cnt[(size_t)j * (S + 1) + r] = t;
            }
        offs[0] = 0;
        for (int r = 0; r <= S; r++) offs[r + 1] = offs[r] + cnt[r];
        for (int j = 0; j < n && ok; j++) {
            int C = caps[j] + 1;
            if (!(rank[j] = (uint64_t *)malloc((size_t)(S + 1) * C * sizeof(uint64_t)))) { ok = 0; break; }
            for (int r = 0; r <= S; r++) {
                uint64_t acc = 0;
                for (int v = 0; v < C; v++) {
                    rank[j][(size_t)r * C + v] = acc;
                    if (eg_units(v) <= r) acc += cnt[(size_t)(j + 1) * (S + 1) + r - eg_units(v)];
                }
            }
        }
    }
    void *m = MAP_FAILED;
    uint64_t bytes = ok ? offs[S + 1] * (fmt ? 1 : 2) : 0;
    if (ok) {
        char file[4096];
        snprintf(file, sizeof file, "%s/%s_a%d.%s", dir, blk_name[sh], a, fmt ? "mv8" : "u16");
        FILE *fp = fopen(file, "rb");
        if (fp) {
            fseek(fp, 0, SEEK_END);
            if ((uint64_t)ftell(fp) == bytes) m = mmap(NULL, bytes, PROT_READ, MAP_SHARED, fileno(fp), 0);
            fclose(fp);
        }
    }
    free(cnt);
    if (m == MAP_FAILED) {
        free(offs);
        for (int j = 0; j < n; j++) free(rank[j]);
        return -1;
    }
    madvise(m, bytes, MADV_RANDOM);
    blk_offs[sh][a] = offs;
    for (int j = 0; j < n; j++) blk_rank[sh][a][j] = rank[j];
    blk_bytes[sh][a] = bytes;
    blk_fmt[sh][a] = fmt;
    blk_map[sh][a] = m;                                        /* last: a table is used only once all is set */
    return 0;
}
int nt_block_load(const char *dir, int sh, int a, const int *freec, const int *drops, int nfree) {
    return nt_block_load_fmt(dir, sh, a, freec, drops, nfree, 0);
}
/* Table (sh, a)'s chance for a board as it stands (the block in the shape's place), or -1 if the table is not
 * loaded or the board is not one of its positions (block not regular, anchor below a, a free tile above its cap).
 * For tests. */
float nt_block_value(uint64_t lo, uint64_t hi, int sh, int a) {
    if (sh < 0 || sh > 1 || a < BLK_AMIN || a > BLK_AMAX || !blk_map[sh][a]) return -1.0f;
    board_t b = mk(lo, hi);
    uint8_t c[16];
    for (int i = 0; i < 16; i++) c[i] = (uint8_t)cell(b, i);
    if (blk_anchor(sh, c, 0) < a || !blk_fits(sh, c, a)) return -1.0f;
    if (blk_fmt[sh][a]) return blk_value6(((const uint8_t *)blk_map[sh][a])[blk_index(sh, a, c)] >> 2);
    return blk_get(sh, a, c);
}
/* bit a of the result: table (sh, a) is loaded */
int nt_block_loaded(int sh) {
    int m = 0;
    for (int a = BLK_AMIN; sh >= 0 && sh <= 1 && a <= BLK_AMAX; a++) if (blk_map[sh][a]) m |= 1 << a;
    return m;
}
/* Moves the block tier has chosen so far (every network and thread); reset = 1 sets the count back to 0. */
long nt_block_moves(int reset) {
    return reset ? __atomic_exchange_n(&blk_count, 0, __ATOMIC_RELAXED) : __atomic_load_n(&blk_count, __ATOMIC_RELAXED);
}
void nt_set_block_tier(void *p, int on) { ((net_t *)p)->block_tier = on != 0; }
int nt_get_block_tier(void *p) { return ((net_t *)p)->block_tier; }
void nt_set_block_from(void *p, int64_t scale) { ((net_t *)p)->block_from = scale < 0 ? 0 : scale; }
int64_t nt_get_block_from(void *p) { return ((net_t *)p)->block_from; }
/* Chooser options (see the block tier): set between searches. */
void nt_set_block_min(void *p, int sh, float v) { if (sh >= 0 && sh <= 1) ((net_t *)p)->block_min[sh] = v > 0.0f ? v : 0.0f; }
float nt_get_block_min(void *p, int sh) { return sh >= 0 && sh <= 1 ? ((net_t *)p)->block_min[sh] : -1.0f; }
void nt_set_block_b5_first(void *p, int on) { ((net_t *)p)->block_b5_first = on != 0; }
int nt_get_block_b5_first(void *p) { return ((net_t *)p)->block_b5_first; }
void nt_set_block_far(void *p, int mode) { ((net_t *)p)->block_far = mode < 0 ? 0 : mode > 2 ? 2 : mode; }
int nt_get_block_far(void *p) { return ((net_t *)p)->block_far; }
void nt_set_block_step(void *p, float v) { ((net_t *)p)->block_step = v > 0.0f ? v : 0.0f; }
float nt_get_block_step(void *p) { return ((net_t *)p)->block_step; }
void nt_set_block_loose(void *p, int on) { ((net_t *)p)->block_loose = on != 0; }
int nt_get_block_loose(void *p) { return ((net_t *)p)->block_loose; }

/* The board the search evaluates for the root b: downgraded (see downgrade) while it holds the network's threshold
 * tile and the stage rule allows. */
/* The best table chance of an afterstate on the real board (before the new tile), over the formations without lift
 * (the lifted tables aim at nearer goals) and every table that holds it with kmin or more locked tiles; 0 if none. */
static float eg_entry(board_t after, int kmin) {
    uint8_t c[16];
    for (int i = 0; i < 16; i++) c[i] = (uint8_t)cell(after, i);
    float best = 0.0f;
    for (int f = 0; f < eg_nfam; f++) {
        if (eg_lift[f] || eg_wob[f]) continue;
        for (int s = 0; s < 8; s++) {
            uint8_t o[16], real[16];
            int nb, kmax = eg_orient(f, c, s, o, real, &nb);
            int k0 = kmin > EG_MIN ? kmin : EG_MIN;
            if (k0 <= nb) k0 = nb + 1;
            for (int k = k0; k <= kmax; k++) {
                if (!eg_usable(f, o, k) || !eg_pre[f][k]) continue;   /* tables built in advance only: no lock */
                float v = eg_after(f, o, k);
                if (v > best) best = v;
            }
        }
    }
    return best;
}

static board_t root_board(const net_t *net, board_t b) {
    /* Again while the board still holds the threshold tile: after a 65536 one step only brings it to 32768, a
     * board the stages rarely saw; a second step shows it as the 16384 board the first 32768 was shown as. A board
     * whose largest tile is the threshold itself drops below it in one step, so play before a 65536 is unchanged. */
    for (int rep = 0; rep < 4 && net->downgrade && max_exp(b) >= net->downgrade; rep++) {
        /* Only when the downgraded board belongs to the same stage: a stage made for boards with a 32768
         * and a 16384 must see them as they are, or it would never be asked. */
        board_t lower = downgrade(b);
        if (lower == b) break;
        /* A tile above 32768 is beyond what any stage trained on: downgrade it whatever stage that gives. */
        if (!(max_exp(b) > 15 || stage_of(lower, net->bounds, net->n_bounds) == stage_of(b, net->bounds, net->n_bounds)))
            break;
        b = lower;
    }
    return b;
}

void nt_root_board(void *p, uint64_t lo, uint64_t hi, uint64_t *out_lo, uint64_t *out_hi) {
    board_t r = root_board((net_t *)p, mk(lo, hi));
    *out_lo = lo64(r);
    *out_hi = hi64(r);
}

/* ------------------------------------------------------------ heuristic --- */

/* macroxue's hand-written evaluation (github.com/macroxue/2048-ai, node.h: BuildScoreMap, Evaluate), for the late
 * game, where the tables have seen too little to tell boards apart. A tile 2^r scores r << r. A line of four, read
 * from its first cell, scores its first tile, plus for each pair of neighbours a, b: a + b when a >= b, else
 * 12 (a - b), plus a again when they are equal. A board scores its rows read left to right plus its columns read
 * top to bottom (his non-interactive player: one corner, the top left). */
#define HEUR_FROM 49152          /* boards that hold a 32768 and a 16384, or more (see board_scale) */
static int32_t *heur_line;       /* by line of four, its first cell in the low bits */
static pthread_once_t heur_once = PTHREAD_ONCE_INIT;

static void heur_init(void) {
    heur_line = (int32_t *)malloc(ROW_N * sizeof(int32_t));
    for (uint32_t i = 0; i < ROW_N; i++) {
        int64_t t[4];
        for (int j = 0; j < 4; j++) {
            int r = (int)((i >> (CB * j)) & CMASK);
            t[j] = r <= MAX_EXP ? (int64_t)r << r : 0;
        }
        int64_t s = t[0];
        for (int j = 0; j < 3; j++) {
            s += t[j] >= t[j + 1] ? t[j] + t[j + 1] : (t[j] - t[j + 1]) * 12;
            if (t[j] == t[j + 1]) s += t[j];
        }
        heur_line[i] = (int32_t)s;               /* at most 3 x 12 x (17 << 17) in size: fits */
    }
}

#ifdef NT_SIMD
/* b's rows (lanes 0-3) and columns (lanes 4-7) as lines of four, their first cell in the low bits */
static inline __m256i board_lines(board_t b) {
    const __m128i c = cell_bytes(b);
    const __m128i t = _mm_shuffle_epi8(c, _mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15));
    const __m256i pairs = _mm256_maddubs_epi16(_mm256_set_m128i(t, c), _mm256_set1_epi16(0x2001));   /* c0 + 32 c1 */
    return _mm256_madd_epi16(pairs, _mm256_set1_epi32(0x04000001));                                    /* + 1024 (...) */
}
#endif

static inline __attribute__((always_inline)) int64_t heur_points(board_t b) {
#ifdef NT_SIMD
    uint32_t l[8];
    _mm256_storeu_si256((__m256i *)l, board_lines(b));
    int64_t s = 0;
    for (int r = 0; r < 4; r++) s += heur_line[l[r]] + heur_line[l[4 + r]];
    return s;
#else
    board_t t = transpose(b);
    int64_t s = 0;
    for (int r = 0; r < 4; r++)
        s += heur_line[(uint32_t)(b >> (ROW_BITS * r)) & ROW_MASK] + heur_line[(uint32_t)(t >> (ROW_BITS * r)) & ROW_MASK];
    return s;
#endif
}

static inline double heur_score(board_t b) { return (double)heur_points(b); }

double nt_heur_score(uint64_t lo, uint64_t hi) {
    pthread_once(&heur_once, heur_init);
    return heur_score(mk(lo, hi));
}

static board_t sym_board(board_t b, int s) {
    board_t o = 0;
    for (int i = 0; i < 16; i++) o |= put(cell(b, sym_cell(i, s)), i);
    return o;
}

/* The orientation the heuristic sees the game in, fixed for the whole search of a move: the largest tile nearest
 * the top left corner (fewest steps), then the larger first row (read from the corner), the larger first column,
 * the larger rest read row by row; the first such orientation. */
static int heur_orient(board_t b) {
    static const int order[15] = {0, 1, 2, 3, 4, 8, 12, 5, 6, 7, 9, 10, 11, 13, 14};
    int best = 0, bkey[17];
    for (int s = 0; s < 8; s++) {
        board_t o = sym_board(b, s);
        int key[17], top = max_exp(o), near = 6;
        for (int i = 0; i < 16; i++) if (cell(o, i) == top && i / 4 + i % 4 < near) near = i / 4 + i % 4;
        key[0] = -near;
        for (int j = 0; j < 15; j++) key[1 + j] = cell(o, order[j]);
        key[16] = cell(o, 15);
        int j = 0;
        while (s > 0 && j < 17 && key[j] == bkey[j]) j++;
        if (s == 0 || (j < 17 && key[j] > bkey[j])) { best = s; memcpy(bkey, key, sizeof(key)); }
    }
    return best;
}

int nt_heur_orient(uint64_t lo, uint64_t hi, uint64_t *out_lo, uint64_t *out_hi) {
    board_t b = mk(lo, hi);
    int s = heur_orient(b);
    board_t o = sym_board(b, s);
    *out_lo = lo64(o);
    *out_hi = hi64(o);
    return s;
}

/* His search (node.h: Search, TryAllTiles, TryAllMoves), in the shape of ours: the same spawns, depth and
 * probability cutoff; leaves are afterstates; merges earn nothing; a board with no move is worth `lost`. A spawn
 * node whose own score is below `pass` is not searched further (his pruning; -inf = off). Values share the
 * transposition table with the network's under a tag in the key's unused top bits, which also names pass and
 * lost when they depend on the root. Leaves, whose value is their score alone, have a table of their own. */
typedef struct { board_t tag; double pass, lost, cutoff; int gather; } heur_t;   /* gather: see fast_gather */

/* The tag bits a search's cutoff adds (0: none, the tags of old): bits 88..119 the cutoff as a float. Values
 * searched under another cutoff never answer for these. */
static inline board_t heur_tag_extra(double cutoff) {
    union { float f; uint32_t u; } k = {(float)cutoff};
    return cutoff > 0.0 ? (board_t)k.u << 88 : 0;
}

/* A leaf's score, kept (search_ctx_t.hleaf, 2^HLEAF_BITS of them, direct mapped): the board's 80 bits, lo and the
 * top 16 in hi with bit 31 set (an empty slot matches nothing), and its points. Points fit 32 bits: a line scores
 * from -12 x 3 x (17 << 17) to 3 x 3 x (17 << 17), so eight lines stay within +-2^30. */
#define HLEAF_BITS 12            /* 64 KB a search thread */
typedef struct hleaf { uint64_t lo; uint32_t hi; int32_t points; } hleaf_t;

/* A leaf's value: its score, as heur_score gives it. Any board that scores the same may stand for it, so a leaf
 * can be looked up turned: heur_points(b) == heur_points(transpose(b)), the rows of one being the other's columns. */
static inline double heur_leaf(search_ctx_t *c, board_t b) {
    uint64_t lo = lo64(b);
    uint32_t hi = (uint32_t)hi64(b) | 0x80000000u;
    hleaf_t *e = &c->hleaf[hash128(b) >> (64 - HLEAF_BITS)];
    if (e->lo == lo && e->hi == hi) return (double)e->points;
    int64_t p = heur_points(b);
    e->lo = lo;
    e->hi = hi;
    e->points = (int32_t)p;
    return (double)p;
}

/* The empty cells of b, bit i for cell i. */
static inline unsigned empty_cells(board_t b) {
#ifdef NT_SIMD
    __m128i cells = _mm_set_epi64x((long long)_pdep_u64((uint64_t)(b >> 40), 0x1F1F1F1F1F1F1F1FULL),
                                   (long long)_pdep_u64((uint64_t)b, 0x1F1F1F1F1F1F1F1FULL));
    return (unsigned)_mm_movemask_epi8(_mm_cmpeq_epi8(cells, _mm_setzero_si128()));
#else
    unsigned m = 0;
    for (int i = 0; i < 16; i++) m |= (unsigned)(cell(b, i) == 0) << i;
    return m;
#endif
}

/* A spawn node's moves, made once for all its spawns: a spawn changes one row and one column, so a spawned
 * board's moves are the afterstate's with that row and that column looked up again. */
typedef struct {
    board_t after, t, l, r, u, d;    /* t: after turned; l, r: after moved left, right; u, d: up, down, turned */
    uint32_t row[4], col[4];         /* after's rows and columns (t's rows) */
} hspawn_t;

static inline void hspawn_init(hspawn_t *s, board_t after) {
    s->after = after;
    s->t = transpose(after);
    s->l = s->r = s->u = s->d = 0;
#ifdef NT_SIMD
    _Static_assert(offsetof(hspawn_t, col) == offsetof(hspawn_t, row) + 4 * sizeof(uint32_t), "row, col side by side");
    _mm256_storeu_si256((__m256i *)s->row, board_lines(after));
#endif
    for (int i = 0; i < 4; i++) {
#ifndef NT_SIMD
        s->row[i] = (uint32_t)(after >> (ROW_BITS * i)) & ROW_MASK;
        s->col[i] = (uint32_t)(s->t >> (ROW_BITS * i)) & ROW_MASK;
#endif
        s->l |= (board_t)rowtab[s->row[i]].left << (ROW_BITS * i);
        s->r |= (board_t)rowtab[s->row[i]].right << (ROW_BITS * i);
        s->u |= (board_t)rowtab[s->col[i]].left << (ROW_BITS * i);
        s->d |= (board_t)rowtab[s->col[i]].right << (ROW_BITS * i);
    }
}

/* Tile v spawned in cell i: the board b, b turned (tb), and its moves as do_move makes them (without the points),
 * but for up and down, which are left turned. A move is legal when it changes the board: up, down != tb; left,
 * right != b. */
static inline void hspawn_kid(const hspawn_t *s, int i, int v, board_t *b, board_t *tb, board_t *up, board_t *right,
                              board_t *down, board_t *left) {
    int y = i >> 2, x = i & 3;
    board_t rm = ~((board_t)ROW_MASK << (ROW_BITS * y)), cm = ~((board_t)ROW_MASK << (ROW_BITS * x));
    const rowent_t *re = &rowtab[s->row[y] | (uint32_t)v << (CB * x)], *ce = &rowtab[s->col[x] | (uint32_t)v << (CB * y)];
    *b = s->after | put(v, i);
    *tb = s->t | put(v, 4 * x + y);
    *up = (s->u & cm) | (board_t)ce->left << (ROW_BITS * x);
    *right = (s->r & rm) | (board_t)re->right << (ROW_BITS * y);
    *down = (s->d & cm) | (board_t)ce->right << (ROW_BITS * x);
    *left = (s->l & rm) | (board_t)re->left << (ROW_BITS * y);
}

/* heur_max's choice: the first legal move's value, then any larger one. */
static inline void heur_take(double val, double *best, int *any) {
    if (!*any || val > *best) { *best = val; *any = 1; }
}

/* A spawn node's four moved boards (0 up, 1 right, 2 down, 3 left; up and down turned) with their scores line by
 * line. A spawned board's move is one of them with one line replaced (row y; for up and down, turned row x), so its
 * score is that board's with the replaced line and the four lines across it scored again: the same integers, the
 * same sum exactly, without a turn or a full score per leaf. */
typedef struct {
    int64_t pts[4];                  /* each moved board's heur_points */
    uint32_t row[4][4], col[4][4];   /* its rows and columns (its turned board's rows) */
    int32_t rp[4][4], cp[4][4];      /* their scores */
    unsigned moved[4];               /* bit i: the move changes line i of the afterstate (for up and down, column i) */
} hlines_t;

static inline void hlines_init(hlines_t *L, const hspawn_t *s) {
    const board_t m[4] = {s->u, s->r, s->d, s->l};
#ifdef NT_SIMD
    const __m128i srow = _mm_loadu_si128((const __m128i *)s->row), scol = _mm_loadu_si128((const __m128i *)s->col);
    for (int k = 0; k < 4; k++) {
        const __m256i ln = board_lines(m[k]);
        const __m128i rows = _mm256_castsi256_si128(ln);
        _mm_storeu_si128((__m128i *)L->row[k], rows);
        _mm_storeu_si128((__m128i *)L->col[k], _mm256_extracti128_si256(ln, 1));
        int64_t p = 0;
        for (int i = 0; i < 4; i++) {
            L->rp[k][i] = heur_line[L->row[k][i]];
            L->cp[k][i] = heur_line[L->col[k][i]];
            p += L->rp[k][i] + L->cp[k][i];
        }
        L->pts[k] = p;
        L->moved[k] = ~(unsigned)_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(rows, k & 1 ? srow : scol))) & 15u;
    }
#else
    for (int k = 0; k < 4; k++) {
        board_t t = transpose(m[k]);
        int64_t p = 0;
        unsigned moved = 0;
        for (int i = 0; i < 4; i++) {
            L->row[k][i] = (uint32_t)(m[k] >> (ROW_BITS * i)) & ROW_MASK;
            L->col[k][i] = (uint32_t)(t >> (ROW_BITS * i)) & ROW_MASK;
            L->rp[k][i] = heur_line[L->row[k][i]];
            L->cp[k][i] = heur_line[L->col[k][i]];
            p += L->rp[k][i] + L->cp[k][i];
            moved |= (unsigned)(L->row[k][i] != (k & 1 ? s->row[i] : s->col[i])) << i;
        }
        L->pts[k] = p;
        L->moved[k] = moved;
    }
#endif
}

/* The score of moved board k with its line r replaced by nr (a column unchanged scores as before). */
static inline int64_t hlines_points(const hlines_t *L, int k, int r, uint32_t nr) {
    int64_t p = L->pts[k] - L->rp[k][r] + heur_line[nr];
    uint32_t keep = ~((uint32_t)CMASK << (CB * r));
    for (int j = 0; j < 4; j++)
        p += heur_line[(L->col[k][j] & keep) | ((nr >> (CB * j)) & CMASK) << (CB * r)] - L->cp[k][j];
    return p;
}

/* The sum over the spawns of a spawn node whose spawns' moves all end in leaves (heur_max at depth 0): its value
 * times the number of its empty cells. A leaf's value is its score (heur_score), and a spawned board with no move is
 * worth lost. The best of the legal moves is taken on the integer scores, whose order converting to double keeps. */
static inline double heur_spawns1(const heur_t *h, board_t after, unsigned free_mask) {
    hspawn_t s;
    hspawn_init(&s, after);
    hlines_t L;
    hlines_init(&L, &s);
    double sum = 0.0;
    for (unsigned m = free_mask; m; m &= m - 1) {
        int i = __builtin_ctz(m), y = i >> 2, x = i & 3;
        unsigned ox = ~(1u << x), oy = ~(1u << y);
        for (int v = 1; v <= 2; v++) {
            uint32_t rv = s.row[y] | (uint32_t)v << (CB * x), cv = s.col[x] | (uint32_t)v << (CB * y);
            const rowent_t *re = &rowtab[rv], *ce = &rowtab[cv];
            /* a move is legal when it changes the spawned line or another line (as the afterstate's move did) */
            int g0 = (ce->left != cv) | ((L.moved[0] & ox) != 0), g1 = (re->right != rv) | ((L.moved[1] & oy) != 0);
            int g2 = (ce->right != cv) | ((L.moved[2] & ox) != 0), g3 = (re->left != rv) | ((L.moved[3] & oy) != 0);
            int64_t p0 = hlines_points(&L, 0, x, ce->left), p1 = hlines_points(&L, 1, y, re->right);
            int64_t p2 = hlines_points(&L, 2, x, ce->right), p3 = hlines_points(&L, 3, y, re->left), bp = INT64_MIN;
            bp = g0 && p0 > bp ? p0 : bp;
            bp = g1 && p1 > bp ? p1 : bp;
            bp = g2 && p2 > bp ? p2 : bp;
            bp = g3 && p3 > bp ? p3 : bp;
            double best = (g0 | g1 | g2 | g3) ? (double)bp : h->lost;
            sum += (v == 1 ? 0.9 : 0.1) * best;
        }
    }
    return sum;
}

#ifdef NT_SIMD
/* heur_spawns1 with the four moves side by side in 32-bit lanes (a board's points are within +-2^30, and so is every
 * partial sum: the same integers), their 20 line scores gathered at once: lanes 0-3 (4-7) of a 256-bit vector are
 * moves 0 and 1 (2 and 3), cross line j in lane j. Faster where gathering is (see fast_gather), slower elsewhere. */
static double heur_spawns1_gather(const heur_t *h, board_t after, unsigned free_mask) {
    hspawn_t s;
    hspawn_init(&s, after);
    hlines_t L;
    hlines_init(&L, &s);
    double sum = 0.0;
    const __m256i col01 = _mm256_loadu_si256((const __m256i *)L.col[0]), col23 = _mm256_loadu_si256((const __m256i *)L.col[2]);
    const __m256i cp01 = _mm256_loadu_si256((const __m256i *)L.cp[0]), cp23 = _mm256_loadu_si256((const __m256i *)L.cp[2]);
    const __m256i cellsh = _mm256_setr_epi32(0, CB, 2 * CB, 3 * CB, 0, CB, 2 * CB, 3 * CB), m31 = _mm256_set1_epi32(CMASK);
    const __m256i lo4 = _mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1), hi4 = _mm256_setr_epi32(2, 2, 2, 2, 3, 3, 3, 3);
    const __m128i pts = _mm_setr_epi32((int)L.pts[0], (int)L.pts[1], (int)L.pts[2], (int)L.pts[3]);
    const __m128i moved = _mm_setr_epi32((int)L.moved[0], (int)L.moved[1], (int)L.moved[2], (int)L.moved[3]);
    for (unsigned m = free_mask; m; m &= m - 1) {
        int i = __builtin_ctz(m), y = i >> 2, x = i & 3;
        /* moves 0 and 2 (up, down) replace their turned line x, moves 1 and 3 (right, left) their line y */
        const __m256i sh = _mm256_setr_epi32(CB * x, CB * x, CB * x, CB * x, CB * y, CB * y, CB * y, CB * y);
        const __m256i keep = _mm256_andnot_si256(_mm256_sllv_epi32(m31, sh), _mm256_set1_epi32(-1));
        const __m256i k01 = _mm256_and_si256(col01, keep), k23 = _mm256_and_si256(col23, keep);
        const __m128i base = _mm_sub_epi32(pts, _mm_setr_epi32(L.rp[0][x], L.rp[1][y], L.rp[2][x], L.rp[3][y]));
        /* lanes whose move changes no line but the spawned one: all ones */
        const __m128i other = _mm_cmpeq_epi32(_mm_and_si128(moved, _mm_setr_epi32((int)~(1u << x), (int)~(1u << y),
                                                                                  (int)~(1u << x), (int)~(1u << y))),
                                              _mm_setzero_si128());
        for (int v = 1; v <= 2; v++) {
            uint32_t rv = s.row[y] | (uint32_t)v << (CB * x), cv = s.col[x] | (uint32_t)v << (CB * y);
            const rowent_t *re = &rowtab[rv], *ce = &rowtab[cv];
            const __m128i nr = _mm_setr_epi32((int)ce->left, (int)re->right, (int)ce->right, (int)re->left);
            /* not legal: the move changes neither the spawned line nor another one */
            const __m128i still = _mm_and_si128(_mm_cmpeq_epi32(nr, _mm_setr_epi32((int)cv, (int)rv, (int)cv, (int)rv)), other);
            const __m256i nrw = _mm256_castsi128_si256(nr);
            const __m256i n01 = _mm256_permutevar8x32_epi32(nrw, lo4), n23 = _mm256_permutevar8x32_epi32(nrw, hi4);
            const __m256i i01 = _mm256_or_si256(k01, _mm256_sllv_epi32(_mm256_and_si256(_mm256_srlv_epi32(n01, cellsh), m31), sh));
            const __m256i i23 = _mm256_or_si256(k23, _mm256_sllv_epi32(_mm256_and_si256(_mm256_srlv_epi32(n23, cellsh), m31), sh));
            const __m256i d01 = _mm256_sub_epi32(_mm256_i32gather_epi32(heur_line, i01, 4), cp01);
            const __m256i d23 = _mm256_sub_epi32(_mm256_i32gather_epi32(heur_line, i23, 4), cp23);
            const __m256i t = _mm256_hadd_epi32(d01, d23);      /* move, half: [0a 0b 2a 2b | 1a 1b 3a 3b] */
            const __m128i cs = _mm_shuffle_epi32(_mm_hadd_epi32(_mm256_castsi256_si128(t), _mm256_extracti128_si256(t, 1)),
                                                 _MM_SHUFFLE(3, 1, 2, 0));   /* [0 2 1 3] -> [0 1 2 3] */
            const __m128i p = _mm_add_epi32(_mm_add_epi32(base, _mm_i32gather_epi32(heur_line, nr, 4)), cs);
            double best = h->lost;
            if (_mm_movemask_ps(_mm_castsi128_ps(still)) != 15) {
                __m128i q = _mm_blendv_epi8(p, _mm_set1_epi32(INT32_MIN), still);
                q = _mm_max_epi32(q, _mm_shuffle_epi32(q, _MM_SHUFFLE(1, 0, 3, 2)));
                q = _mm_max_epi32(q, _mm_shuffle_epi32(q, _MM_SHUFFLE(2, 3, 0, 1)));
                best = (double)_mm_cvtsi128_si32(q);
            }
            sum += (v == 1 ? 0.9 : 0.1) * best;
        }
    }
    return sum;
}

/* Whether this thread runs on a core that gathers fast, for heur_spawns1_gather: a performance core of an Intel
 * hybrid processor (cpuid leaf 0x1A; asked once a move, as threads move between cores). On its efficient cores, and
 * on processors not known to gather fast (some pay for a mitigation), single loads win. Either way, the same sums. */
static int cpu_hybrid;
static pthread_once_t cpu_hybrid_once = PTHREAD_ONCE_INIT;
static void cpu_hybrid_init(void) {
    unsigned a, b, c, d;
    cpu_hybrid = __get_cpuid_max(0, NULL) >= 0x1A && __get_cpuid_count(7, 0, &a, &b, &c, &d) && ((d >> 15) & 1);
}
static int fast_gather(void) {
    unsigned a, b, c, d;
    pthread_once(&cpu_hybrid_once, cpu_hybrid_init);
    return cpu_hybrid && __get_cpuid_count(0x1A, 0, &a, &b, &c, &d) && (a >> 24) == 0x40;
}
#else
static int fast_gather(void) { return 0; }
#endif

static double heur_node(search_ctx_t *c, const heur_t *h, board_t after, int depth, double prob);

/* A spawned board b with moves a (a[d] == b: not legal): its best move's value at depth (>= 1, the probability
 * rounded as heur_chance rounds it and not below the cutoff), or lost. */
static double heur_max(search_ctx_t *c, const heur_t *h, board_t b, const board_t a[4], int depth, double prob) {
    double best = h->lost;
    int any = 0;
    for (int d = 0; d < 4; d++)
        if (a[d] != b) heur_take(heur_node(c, h, a[d], depth, prob), &best, &any);
    return best;
}

/* The best of spawned board (i, v)'s moves when they all end in leaves, read off the spawn node's moved boards
 * (as heur_spawns1 does), or lost. */
static inline double hlines_best(const hlines_t *L, const hspawn_t *s, const heur_t *h, int i, int v) {
    int y = i >> 2, x = i & 3;
    unsigned ox = ~(1u << x), oy = ~(1u << y);
    uint32_t rv = s->row[y] | (uint32_t)v << (CB * x), cv = s->col[x] | (uint32_t)v << (CB * y);
    const rowent_t *re = &rowtab[rv], *ce = &rowtab[cv];
    int g0 = (ce->left != cv) | ((L->moved[0] & ox) != 0), g1 = (re->right != rv) | ((L->moved[1] & oy) != 0);
    int g2 = (ce->right != cv) | ((L->moved[2] & ox) != 0), g3 = (re->left != rv) | ((L->moved[3] & oy) != 0);
    int64_t bp = INT64_MIN;
    if (g0) { int64_t p = hlines_points(L, 0, x, ce->left); bp = p > bp ? p : bp; }
    if (g1) { int64_t p = hlines_points(L, 1, y, re->right); bp = p > bp ? p : bp; }
    if (g2) { int64_t p = hlines_points(L, 2, x, ce->right); bp = p > bp ? p : bp; }
    if (g3) { int64_t p = hlines_points(L, 3, y, re->left); bp = p > bp ? p : bp; }
    return (g0 | g1 | g2 | g3) ? (double)bp : h->lost;
}

/* The sum over the spawns of a spawn node deeper down, its children searched to depth. Spawn k (cell by cell, the
 * 2 then the 4) has its moves made, and their table entries fetched, while spawn k - 1 is searched. When a 4's
 * chance is below the cutoff, a 4's moves are leaves: their best is read off line by line (hlines_best) instead. */
static double heur_spawns(search_ctx_t *c, const heur_t *h, board_t after, unsigned free_mask, int depth,
                          double p2, double p4) {
    hspawn_t s;
    hspawn_init(&s, after);
    int cells[16], n = 0;
    for (unsigned m = free_mask; m; m &= m - 1) cells[n++] = __builtin_ctz(m);
    n *= 2;
    int leaf4 = h->cutoff > 0.0 && (double)(float)p4 < h->cutoff;
    hlines_t L;
    if (leaf4) hlines_init(&L, &s);
    if (h->cutoff > 0.0) {   /* as heur_chance rounds them: p2 is not below the cutoff, nor p4 unless leaf4 */
        p2 = (double)(float)p2;
        p4 = (double)(float)p4;
    }
    board_t kid[2], ka[2][4];
    double sum = 0.0;
    for (int k = 0; k < n; k++) {
        for (int j = k == 0 ? 0 : k + 1; j <= k + 1 && j < n; j++) {     /* spawn 0 first, then always the next */
            if (leaf4 && (j & 1)) continue;
            board_t tb, *a = ka[j & 1];
            hspawn_kid(&s, cells[j >> 1], 1 + (j & 1), &kid[j & 1], &tb, &a[0], &a[1], &a[2], &a[3]);
            a[0] = a[0] == tb ? kid[j & 1] : transpose(a[0]);
            a[2] = a[2] == tb ? kid[j & 1] : transpose(a[2]);
            if (c->tt && !((j & 1 ? p4 : p2) < h->cutoff))
                for (int d = 0; d < 4; d++)
                    if (a[d] != kid[j & 1]) __builtin_prefetch(&c->tt[tt_hash(c, a[d] | h->tag)]);
        }
        if (leaf4 && (k & 1)) { sum += 0.1 * hlines_best(&L, &s, h, cells[k >> 1], 2); continue; }
        sum += (k & 1 ? 0.1 : 0.9) * heur_max(c, h, kid[k & 1], ka[k & 1], depth, k & 1 ? p4 : p2);
    }
    return sum;
}

/* With a cutoff (h->cutoff > 0) a node's value depends on the probability it is searched at, so that probability
 * is rounded to a float (paths to one node that differ only in the order of their factors then mostly meet) and a
 * table entry answers only for the same rounded probability, under the same cutoff (in the tag): the value is a
 * function of (board, depth, probability, settings) alone, whatever the table held before, so play is the same
 * whatever games or searches a context ran earlier and on whichever thread. Without a cutoff the probability is
 * never looked at. */
static double heur_chance(search_ctx_t *c, const heur_t *h, board_t after, int depth, double prob) {
    if (h->cutoff > 0.0) {
        prob = (double)(float)prob;
        if (prob < h->cutoff) depth = 0;
    }
    if (depth == 0) return heur_leaf(c, after);
    return heur_node(c, h, after, depth, prob);
}

/* heur_chance at depth >= 1, the probability rounded and not below the cutoff. A pruned node's value, its score,
 * is not kept in the table (scoring again is as quick, and it would push out a searched value). */
static double heur_node(search_ctx_t *c, const heur_t *h, board_t after, int depth, double prob) {
    board_t key = after | h->tag;
    tt_entry_t *e = c->tt ? &c->tt[tt_hash(c, key)] : NULL;
    if (e && e->key == key && e->depth == depth + 1 && (h->cutoff <= 0.0 || e->prob == (float)prob)) return e->val;
    /* a score is finite: with pass = -inf every node is searched, and its own score is not needed */
    if (h->pass != -HUGE_VAL) {
        double v = heur_score(after);
        if (v < h->pass) return v;
    }
    unsigned free_mask = empty_cells(after);
    int empty = __builtin_popcount(free_mask);
    double p2 = prob * 0.9 / empty;
    /* the spawns' moves are all leaves: at depth 1, or when even a 2's chance is below the cutoff */
    double sum = depth == 1 || (h->cutoff > 0.0 && (double)(float)p2 < h->cutoff)
                     ? (
#ifdef NT_SIMD
                        h->gather ? heur_spawns1_gather(h, after, free_mask) :
#endif
                        heur_spawns1(h, after, free_mask))
                     : heur_spawns(c, h, after, free_mask, depth - 1, p2, prob * 0.1 / empty);
    double v = sum / empty;
    if (e) {
        e->key = key;
        e->depth = (uint8_t)(depth + 1);
        e->val = v;
        e->prob = (float)prob;
    }
    return v;
}

/* The orientation of the search for the real board b: heur_orient's (1), the board's own (2), or heur_orient's for
 * the first board the heuristic plays in this game, kept until the game ends (3, sticky: the anchor corner cannot
 * flip while the largest tile is away from it). */
static int heur_sym(search_ctx_t *c, board_t b) {
    if (c->net->heur == 2) return 0;
    if (c->net->heur != 3) return heur_orient(b);
    if (c->heur_sym < 0) c->heur_sym = heur_orient(b);
    return c->heur_sym;
}

/* The move for the real board b, searched in the orientation heur_sym picks: each move is made on b and its
 * afterstate turned. Without pruning, his settings without his tables (-T): a loss is worth -2^22. With it, his
 * settings beside his tables: a loss is worth -max(2^17, 2 x the largest tile's score), and spawn nodes below
 * twice the largest tile's score are not searched further, unless the root itself scores below 0. */
static int heur_best(search_ctx_t *c, board_t b, int depth, double cutoff) {
    pthread_once(&heur_once, heur_init);
    if (!c->hleaf) c->hleaf = (hleaf_t *)calloc((size_t)1 << HLEAF_BITS, sizeof(hleaf_t));
    int s = heur_sym(c, b), top = max_exp(b);
    cutoff = cutoff > 0.0 ? (double)(float)cutoff : 0.0;      /* the cutoff the tag names, exactly */
    board_t extra = heur_tag_extra(cutoff);
    heur_t h = {((board_t)0x80 << 120) | extra, -HUGE_VAL, -(double)(1 << 22), cutoff, fast_gather()};
    if (c->net->heur_prune) {
        double ts = (double)((int64_t)top << top);
        /* 1: his small build's rule (prune unless the root scores below 0); 2: his big build's (prune only when the
         * root scores at least twice the largest tile's score) */
        int open = heur_score(sym_board(b, s)) < (c->net->heur_prune == 2 ? 2.0 * ts : 0.0);
        h.pass = open ? -HUGE_VAL : 2.0 * ts;
        h.lost = -fmax((double)(1 << 17), 2.0 * ts);
        h.tag = ((board_t)(0xC0 | (open ? 0x20 : 0) | top) << 120) | extra;
    }
    int best = -1;
    double bestv = 0.0;
    for (int d = 0; d < 4; d++) {
        int r;
        board_t a = do_move(b, d, &r);
        if (a == b) continue;
        double v = heur_chance(c, &h, sym_board(a, s), depth, 1.0);
        if (best < 0 || v > bestv) { bestv = v; best = d; }
    }
    if (c->net->heur_prune == 2 && best >= 0 && bestv < 0.0) {   /* big build: in trouble, search again unpruned */
        heur_t h0 = {((board_t)0x80 << 120) | extra, -HUGE_VAL, -(double)(1 << 22), cutoff, h.gather};
        best = -1;
        for (int d = 0; d < 4; d++) {
            int r;
            board_t a = do_move(b, d, &r);
            if (a == b) continue;
            double v = heur_chance(c, &h0, sym_board(a, s), depth, 1.0);
            if (best < 0 || v > bestv) { bestv = v; best = d; }
        }
    }
    return best;
}

/* Not for use while games are being played on other threads. */
void nt_set_heur(void *p, int on, int prune) {
    ((net_t *)p)->heur = on < 0 ? 0 : on > 3 ? 3 : on;   /* 1: turned per move, 2: as given, 3: turned once a game */
    ((net_t *)p)->heur_prune = prune < 0 ? 0 : prune > 2 ? 2 : prune;   /* 2: his big build's rules */
}
int nt_get_heur(void *p, int *prune) { *prune = ((net_t *)p)->heur_prune; return ((net_t *)p)->heur; }
void nt_set_heur_depth(void *p, int depth) { ((net_t *)p)->heur_depth = depth < 0 ? 0 : depth; }
int nt_get_heur_depth(void *p) { return ((net_t *)p)->heur_depth; }
void nt_set_heur_from(void *p, int64_t from) { ((net_t *)p)->heur_from = from < 0 ? 0 : from; }
int64_t nt_get_heur_from(void *p) { return ((net_t *)p)->heur_from; }
void nt_set_heur_cutoff(void *p, double cutoff) { ((net_t *)p)->heur_cutoff = cutoff > 0.0 ? cutoff : 0.0; }
double nt_get_heur_cutoff(void *p) { return ((net_t *)p)->heur_cutoff; }

/* Depth tiers: n pairs (scale[i], depth[i]), each with its cutoff (cutoffs NULL or < 0: heur_cutoff's). A late board
 * is searched at the depth (and cutoff) of the largest scale its tile set (board_scale) reaches; below every scale,
 * at heur_depth. n = 0 clears. Returns the tiers kept (scales sorted, at most HEUR_SCHED_MAX, depth at least 1;
 * -1, nothing changed, when an entry is out of range or a scale repeats). */
int nt_set_heur_schedule(void *p, const int64_t *scale, const int *depth, const double *cutoff, int n) {
    net_t *net = (net_t *)p;
    if (n < 0 || n > HEUR_SCHED_MAX) return -1;
    int64_t sc[HEUR_SCHED_MAX];
    int dp[HEUR_SCHED_MAX];
    double ct[HEUR_SCHED_MAX];
    for (int i = 0; i < n; i++) {
        if (scale[i] < 0 || depth[i] < 1 || depth[i] > 254) return -1;
        int k = i;                                                /* insertion sort by scale */
        while (k > 0 && sc[k - 1] > scale[i]) { sc[k] = sc[k - 1]; dp[k] = dp[k - 1]; ct[k] = ct[k - 1]; k--; }
        if (k > 0 && sc[k - 1] == scale[i]) return -1;
        sc[k] = scale[i];
        dp[k] = depth[i];
        ct[k] = cutoff && cutoff[i] >= 0.0 ? cutoff[i] : -1.0;
    }
    net->heur_sched_n = n;
    for (int i = 0; i < n; i++) { net->heur_sched_scale[i] = sc[i]; net->heur_sched_depth[i] = dp[i]; net->heur_sched_cutoff[i] = ct[i]; }
    return n;
}
int nt_get_heur_schedule(void *p, int64_t *scale, int *depth, double *cutoff) {
    net_t *net = (net_t *)p;
    for (int i = 0; i < net->heur_sched_n; i++) {
        scale[i] = net->heur_sched_scale[i]; depth[i] = net->heur_sched_depth[i]; cutoff[i] = net->heur_sched_cutoff[i];
    }
    return net->heur_sched_n;
}

/* best_move's search at depth 0 on the tables alone (b the root board, real the board played): every legal move's
 * afterstate is indexed and its entries requested first, then each is summed in net_value's order, so the lookups
 * of all of them are in flight together: chance_node's values at depth 0, the same move. The leaf table is left
 * out: a root's afterstates are almost never met again (2 hits in 5.4 million on whole games), and a cached
 * value is the same number. */
static int best_leaf(const net_t *net, board_t b, board_t real) {
    board_t a[4];
    int r[4], st[4], ok[4];
    uint32_t idx[4][MAX_PATTERNS * 8];
    const board_t t = transpose(b);                            /* up and down turn the same board */
    a[0] = transpose(slide_left(t, &r[0]));
    a[1] = slide_right(b, &r[1]);
    a[2] = transpose(slide_right(t, &r[2]));
    a[3] = slide_left(b, &r[3]);
    for (int d = 0; d < 4; d++) {
        int rr;
        ok[d] = a[d] != b && (b == real || do_move(real, d, &rr) != real);   /* not legal on the twin only */
        if (!ok[d]) continue;
        uint8_t cc[16];
        unpack_cells(a[d], cc);
        int s0 = 0;
        if (net->n_bounds) {
            int64_t scale = 0;
            for (int i = 0; i < 16; i++) scale |= (int64_t)1 << cc[i];
            while (s0 < net->n_bounds && (scale & ~(int64_t)1) >= net->bounds[s0]) s0++;
        }
        st[d] = s0;
        cells_indices(net, cc, s0, idx[d]);
    }
    int best = -1;
    double bestv = 0.0;
    for (int d = 0; d < 4; d++) {
        if (!ok[d]) continue;
        double v = (double)r[d] + (double)sum_entries(net, st[d], idx[d]);
        if (best < 0 || v > bestv) { bestv = v; best = d; }
    }
    return best;
}

static int best_move(search_ctx_t *c, board_t b, int depth) {
    int held = 0;
    if (c->net->endgame) {                                     /* an exact table, when the board is one of its positions */
        int d = eg_choose(b, c->net->endgame, &held);
        if (d >= 0) return d;
    }
    if (c->net->block_tier && !held &&                        /* a block-tier table, when no ladder table holds it */
        (!c->net->block_from || board_scale(b) >= c->net->block_from)) {
        int d = blk_choose(c->net, b);
        if (d >= 0) return d;
    }
    board_t real = b;
    if (c->net->deep_depth > depth) {                          /* a deeper search while the board holds certain tiles */
        unsigned present = 0;
        for (int i = 0; i < 16; i++) present |= 1u << cell(real, i);
        if ((present & c->net->deep_need) == c->net->deep_need) depth = c->net->deep_depth;
    }
    int heur = c->net->heur && board_scale(real) >= (c->net->heur_from ? c->net->heur_from : HEUR_FROM);   /* the late game by hand: the real board, no bonus */
    double hbase = c->net->heur_cutoff > 0.0 ? c->net->heur_cutoff : c->cutoff, hcut = hbase;
    if (!heur) b = root_board(c->net, b);
    else {
        int hd = c->net->heur_depth;
        if (c->net->heur_sched_n) {                            /* the tier of the largest scale reached */
            int64_t sc = board_scale(real);
            for (int i = 0; i < c->net->heur_sched_n && sc >= c->net->heur_sched_scale[i]; i++) {
                hd = c->net->heur_sched_depth[i];
                hcut = c->net->heur_sched_cutoff[i] >= 0.0 ? c->net->heur_sched_cutoff[i] : hbase;
            }
        }
        if (hd) depth = hd;
    }
    int cap = c->net->depth_cap[count_empty(b)];
    if (cap && depth > cap) depth = cap;
    if (heur) return heur_best(c, b, depth, hcut);
    if (depth == 0 && !c->net->flags && !(c->net->leaf_snake > 0.0) && !(c->net->eg_bonus > 0.0 && c->net->endgame))
        return best_leaf(c->net, b, real);
    int best = -1;
    double bestv = 0.0;
    for (int d = 0; d < 4; d++) {
        int r;
        board_t a = do_move(b, d, &r);
        if (a == b) continue;
        if (b != real && do_move(real, d, &r) == real) continue;   /* legal on the twin only (tiles at the top) */
        a = do_move(b, d, &r);
        double v = (double)r + chance_node(c, a, depth, 1.0);
        if (c->net->eg_bonus > 0.0 && c->net->endgame) {          /* into a table position on the real board */
            board_t ra = do_move(real, d, &r);
            v += c->net->eg_bonus * eg_entry(ra, c->net->endgame);
        }
        if (best < 0 || v > bestv) { bestv = v; best = d; }
    }
    return best;
}

static search_ctx_t *main_ctx(net_t *net, double cutoff) {
    if (!net->main_ctx) net->main_ctx = ctx_create(net, cutoff);
    ctx_sync(net->main_ctx, cutoff);
    return net->main_ctx;
}

int nt_best_move(void *p, uint64_t lo, uint64_t hi, int depth, double cutoff) {
    net_t *net = (net_t *)p;
    return best_move(main_ctx(net, cutoff), mk(lo, hi), depth);
}

/* As nt_best_move, but each calling thread keeps its own search context for this network, so games may be played
 * on several threads at once (nt_best_move shares one). new_game: start a new game first (the sticky heuristic
 * orientation is chosen afresh and the tables of the last game are dropped). The context lives until the thread ends. */
static __thread search_ctx_t *tl_ctx;
static __thread const net_t *tl_net;
int nt_best_move_mt(void *p, uint64_t lo, uint64_t hi, int depth, double cutoff, int new_game) {
    net_t *net = (net_t *)p;
    if (tl_ctx && tl_net != net) { ctx_free(tl_ctx); tl_ctx = NULL; }
    if (!tl_ctx) { tl_ctx = ctx_create(net, cutoff); tl_net = net; }
    ctx_sync(tl_ctx, cutoff);
    if (new_game) ctx_new_game(tl_ctx);
    return best_move(tl_ctx, mk(lo, hi), depth);
}

/* Evil mode (game2048/core.py "evil": the new tile goes wherever the player's best reply is worst). A minimax
 * search with alpha-beta: max over the player's moves, min over every placement (each empty cell, 2 or 4), to
 * `depth` placements; a placement after which no move is left is a loss, worse the sooner it comes. Leaves are
 * afterstates, scored by `leaf`: 0 the network's value, 1 core.heuristic_value (128 per empty cell plus the value
 * of every pair of equal neighbours). Each thread keeps its own transposition table (afterstate, depth, bound). */
#define EVIL_LOSS (-1e15)
#define EVIL_TT_BITS 21
typedef struct { board_t key; double val; int8_t depth, bound; } evil_tt_t;    /* bound: 0 exact, 1 lower, 2 upper */
static __thread evil_tt_t *evil_tt;

static double evil_leaf(const net_t *net, board_t a, int leaf) {
    if (leaf == 0) return (double)net_value(net, a);
    double v = 0.0;
    for (int i = 0; i < 16; i++) {
        int e = cell(a, i);
        if (!e) { v += 128.0; continue; }
        if ((i & 3) < 3 && cell(a, i + 1) == e) v += (double)(1 << e);
        if (i < 12 && cell(a, i + 4) == e) v += (double)(1 << e);
    }
    return v;
}

static double evil_min(const net_t *net, board_t a, int depth, double alpha, double beta, int leaf);

static double evil_max(const net_t *net, board_t s, int depth, double alpha, double beta, int leaf) {
    double best = 0.0;
    int any = 0;
    for (int d = 0; d < 4; d++) {
        int r;
        board_t a = do_move(s, d, &r);
        if (a == s) continue;
        double v = (double)r + evil_min(net, a, depth, alpha - r, beta - r, leaf);
        if (!any || v > best) { best = v; any = 1; }
        if (best > alpha) alpha = best;
        if (alpha >= beta) break;
    }
    return any ? best : EVIL_LOSS * (1.0 + depth);     /* no move left: lost, and sooner is worse */
}

static double evil_min(const net_t *net, board_t a, int depth, double alpha, double beta, int leaf) {
    if (depth == 0) return evil_leaf(net, a, leaf);
    evil_tt_t *e = &evil_tt[hash128(a) >> (64 - EVIL_TT_BITS)];
    if (e->key == a && e->depth == depth) {
        if (e->bound == 0) return e->val;
        if (e->bound == 1 && e->val >= beta) return e->val;
        if (e->bound == 2 && e->val <= alpha) return e->val;
    }
    double a0 = alpha, b0 = beta, worst = HUGE_VAL;
    for (int i = 0; i < 16 && worst > alpha; i++) {
        if (cell(a, i)) continue;
        for (int v = 1; v <= 2; v++) {
            double x = evil_max(net, a | put(v, i), depth - 1, alpha, beta, leaf);
            if (x < worst) worst = x;
            if (worst < beta) beta = worst;
            if (worst <= alpha) break;
        }
    }
    if (worst == HUGE_VAL) worst = evil_leaf(net, a, leaf);     /* no empty cell: cannot happen after a move */
    e->key = a; e->depth = (int8_t)depth; e->val = worst;
    e->bound = worst <= a0 ? 2 : worst >= b0 ? 1 : 0;
    return worst;
}

/* Evil mode with the placer modelled exactly: core.Game puts the tile at the placement (cell, 2 or 4) whose best
 * reply (reward + evaluator(afterstate)) is lowest, and any placement that leaves no move ends the game. Its
 * evaluator: adv 0 core.heuristic_value (the leaf-1 score above), 1 the network. Placements tied at the lowest
 * value are drawn at random there; here the worst of them for the player counts. So the search branches only on
 * the player's moves: `depth` placements deep, with an exact transposition table (spawned board, depth). */
#define EVIL_MODEL_TT_BITS 22
typedef struct { board_t key; double val; int depth; } evil_mtt_t;
static __thread evil_mtt_t *evil_mtt;

static double evil_reply(const net_t *net, board_t s, int adv) {          /* -HUGE_VAL: no move after s */
    double best = -HUGE_VAL;
    for (int d = 0; d < 4; d++) {
        int r;
        board_t a = do_move(s, d, &r);
        if (a == s) continue;
        double v = (double)r + evil_leaf(net, a, adv == 0 ? 1 : 0);
        if (v > best) best = v;
    }
    return best;
}

/* The placer's choices on afterstate a: up to 32 boards tied at the lowest reply value; 0 when the board is full. */
static int evil_placements(const net_t *net, board_t a, int adv, board_t *out, int *dead) {
    double low = HUGE_VAL;
    int n = 0;
    *dead = 0;
    for (int i = 0; i < 16; i++) {
        if (cell(a, i)) continue;
        for (int v = 1; v <= 2; v++) {
            board_t s = a | put(v, i);
            double x = evil_reply(net, s, adv);
            if (x == -HUGE_VAL) { *dead = 1; return 0; }     /* it ends the game whenever it can */
            if (x < low) { low = x; n = 0; }
            if (x == low) out[n++] = s;
        }
    }
    return n;
}

static double evil_model_after(const net_t *net, board_t a, int depth, int leaf, int adv);

static double evil_model_max(const net_t *net, board_t s, int depth, int leaf, int adv) {
    evil_mtt_t *e = &evil_mtt[hash128(s) >> (64 - EVIL_MODEL_TT_BITS)];
    if (e->key == s && e->depth == depth) return e->val;
    double best = 0.0;
    int any = 0;
    for (int d = 0; d < 4; d++) {
        int r;
        board_t a = do_move(s, d, &r);
        if (a == s) continue;
        double v = (double)r + evil_model_after(net, a, depth, leaf, adv);
        if (!any || v > best) { best = v; any = 1; }
    }
    if (!any) best = EVIL_LOSS * (1.0 + depth);
    e->key = s; e->depth = depth; e->val = best;
    return best;
}

static double evil_model_after(const net_t *net, board_t a, int depth, int leaf, int adv) {
    if (depth == 0) return evil_leaf(net, a, leaf);
    board_t kids[32];
    int dead, n = evil_placements(net, a, adv, kids, &dead);
    if (dead) return EVIL_LOSS * (1.0 + depth);
    if (n == 0) return evil_leaf(net, a, leaf);
    double worst = HUGE_VAL;
    for (int k = 0; k < n; k++) {
        double x = evil_model_max(net, kids[k], depth - 1, leaf, adv);
        if (x < worst) worst = x;
    }
    return worst;
}

int nt_evil_model_best(void *p, uint64_t lo, uint64_t hi, int depth, int leaf, int adv, double *value) {
    const net_t *net = (const net_t *)p;
    if (!evil_mtt && !(evil_mtt = (evil_mtt_t *)calloc((size_t)1 << EVIL_MODEL_TT_BITS, sizeof(evil_mtt_t)))) return -1;
    board_t b = mk(lo, hi);
    int best = -1;
    double bestv = 0.0;
    for (int d = 0; d < 4; d++) {
        int r;
        board_t a = do_move(b, d, &r);
        if (a == b) continue;
        double v = (double)r + evil_model_after(net, a, depth, leaf, adv);
        if (best < 0 || v > bestv) { bestv = v; best = d; }
    }
    if (value) *value = bestv;
    return best;
}

/* The player's move against evil spawns, searched `depth` placements deep (-1: no move); *value its worth. */
int nt_evil_best(void *p, uint64_t lo, uint64_t hi, int depth, int leaf, double *value) {
    const net_t *net = (const net_t *)p;
    if (!evil_tt && !(evil_tt = (evil_tt_t *)calloc((size_t)1 << EVIL_TT_BITS, sizeof(evil_tt_t)))) return -1;
    board_t b = mk(lo, hi);
    int best = -1;
    double bestv = 0.0;
    for (int d = 0; d < 4; d++) {
        int r;
        board_t a = do_move(b, d, &r);
        if (a == b) continue;
        double v = (double)r + evil_min(net, a, depth, best < 0 ? -HUGE_VAL : bestv - r, HUGE_VAL, leaf);
        if (best < 0 || v > bestv) { bestv = v; best = d; }
    }
    if (value) *value = bestv;
    return best;
}

/* nt_best_move's games: nt_heur_new_game starts a new one (the sticky heuristic orientation is chosen afresh);
 * nt_heur_game_sym is the orientation chosen in the current one (-1: none yet). */
void nt_heur_new_game(void *p) {
    net_t *net = (net_t *)p;
    if (net->main_ctx) ctx_new_game(net->main_ctx);
}
int nt_heur_game_sym(void *p) {
    net_t *net = (net_t *)p;
    return net->main_ctx ? net->main_ctx->heur_sym : -1;
}

double nt_search_value(void *p, uint64_t lo, uint64_t hi, int depth, double cutoff) {
    net_t *net = (net_t *)p;
    return max_node(main_ctx(net, cutoff), mk(lo, hi), depth, 1.0);
}

typedef struct {
    net_t *net;
    int depth;
    double cutoff;
    long *next, n, first;   /* game g of the job is game first + g of the seed */
    uint64_t seed;
    int64_t *scores;
    int32_t *maxtiles, *moves;
} play_job_t;

static void *play_worker(void *arg) {
    play_job_t *j = (play_job_t *)arg;
    search_ctx_t *c = ctx_create(j->net, j->cutoff);
    for (;;) {
        long g = __atomic_fetch_add(j->next, 1, __ATOMIC_RELAXED);
        if (g >= j->n) break;
        uint64_t rng = game_seed(j->seed, j->first + g);
        board_t b = spawn(spawn(0, &rng), &rng);
        int64_t sc = 0;
        int32_t mv = 0;
        ctx_new_game(c);
        for (;;) {
            int d = best_move(c, b, j->depth);
            if (d < 0) break;
            int r;
            b = spawn(do_move(b, d, &r), &rng);
            sc += r;
            mv++;
        }
        j->scores[g] = sc;
        j->maxtiles[g] = max_exp(b) ? (1 << max_exp(b)) : 0;
        j->moves[g] = mv;
    }
    ctx_free(c);
    return NULL;
}

/* Games first .. first + games - 1 of the seed. A game depends on its number and
 * the seed alone, so an evaluation can be cut into pieces, run anywhere in any
 * order, and add up to the same games. */
/* One game of the seed, played exactly as nt_play_from plays it, with its history kept: the board before
 * each move (as two 64-bit halves) and the move made, then the final board. At most `cap` boards are kept
 * (the game is played to its end regardless); *n_boards is how many were. Returns the score. */
int64_t nt_play_trace(void *p, long game, int depth, double cutoff, uint64_t seed, long cap,
                      uint64_t *boards_lohi, int8_t *dirs, long *n_boards, int32_t *maxtile, int32_t *moves) {
    net_t *net = (net_t *)p;
    search_ctx_t *c = ctx_create(net, cutoff);
    uint64_t rng = game_seed(seed, game);
    board_t b = spawn(spawn(0, &rng), &rng);
    int64_t sc = 0;
    int32_t mv = 0;
    long kept = 0;
    ctx_new_game(c);
    for (;;) {
        int d = best_move(c, b, depth);
        if (kept < cap) {
            boards_lohi[2 * kept] = lo64(b);
            boards_lohi[2 * kept + 1] = hi64(b);
            dirs[kept] = (int8_t)d;                      /* -1 on the final board */
            kept++;
        }
        if (d < 0) break;
        int r;
        b = spawn(do_move(b, d, &r), &rng);
        sc += r;
        mv++;
    }
    ctx_free(c);
    *n_boards = kept;
    *maxtile = max_exp(b) ? (1 << max_exp(b)) : 0;
    *moves = mv;
    return sc;
}

void nt_play_from(void *p, long games, long first, int depth, double cutoff, int threads, uint64_t seed,
                  int64_t *scores, int32_t *maxtiles, int32_t *moves) {
    long next = 0;
    play_job_t job = {(net_t *)p, depth, cutoff, &next, games, first, seed, scores, maxtiles, moves};
    run_workers(play_worker, &job, threads);
}

/* Games ids[0 .. n - 1] of the seed (any numbers, in any order), each played exactly as nt_play_trace plays it,
 * with its wall-clock seconds. One search context a thread for the whole list, not one a game. With cutoff 0 a
 * cached search value depends on its board and depth alone, so a context's table carried from game to game
 * changes no move; with a cutoff it depends on the probability the node was reached with, so the table is
 * cleared before each game, as a fresh context would be. */
typedef struct {
    net_t *net;
    int depth;
    double cutoff;
    long *next, n;
    const int64_t *ids;
    uint64_t seed;
    int64_t *scores;
    int32_t *maxtiles, *moves;
    double *seconds;
} list_job_t;

static void *list_worker(void *arg) {
    list_job_t *j = (list_job_t *)arg;
    search_ctx_t *c = ctx_create(j->net, j->cutoff);
    size_t tt_bytes = (((size_t)1 << c->bits) + ((size_t)1 << LEAF_BITS)) * sizeof(tt_entry_t);
    int used = 0;
    for (;;) {
        long i = __atomic_fetch_add(j->next, 1, __ATOMIC_RELAXED);
        if (i >= j->n) break;
        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        if (used && j->cutoff != 0.0 && c->tt) memset(c->tt, 0, tt_bytes);
        used = 1;
        uint64_t rng = game_seed(j->seed, (long)j->ids[i]);
        board_t b = spawn(spawn(0, &rng), &rng);
        int64_t sc = 0;
        int32_t mv = 0;
        ctx_new_game(c);
        for (;;) {
            int d = best_move(c, b, j->depth);
            if (d < 0) break;
            int r;
            b = spawn(do_move(b, d, &r), &rng);
            sc += r;
            mv++;
        }
        clock_gettime(CLOCK_MONOTONIC, &t1);
        j->scores[i] = sc;
        j->maxtiles[i] = max_exp(b) ? (1 << max_exp(b)) : 0;
        j->moves[i] = mv;
        if (j->seconds) j->seconds[i] = (double)(t1.tv_sec - t0.tv_sec) + 1e-9 * (double)(t1.tv_nsec - t0.tv_nsec);
    }
    ctx_free(c);
    return NULL;
}

void nt_play_games(void *p, const int64_t *ids, long n, int depth, double cutoff, int threads, uint64_t seed,
                   int64_t *scores, int32_t *maxtiles, int32_t *moves, double *seconds) {
    long next = 0;
    list_job_t job = {(net_t *)p, depth, cutoff, &next, n, ids, seed, scores, maxtiles, moves, seconds};
    run_workers(list_worker, &job, threads < 1 ? 1 : threads > n ? (int)(n > 0 ? n : 1) : threads);
}

void nt_play(void *p, long games, int depth, double cutoff, int threads, uint64_t seed,
             int64_t *scores, int32_t *maxtiles, int32_t *moves) {
    nt_play_from(p, games, 0, depth, cutoff, threads, seed, scores, maxtiles, moves);
}

/* Play games and keep, from each, the first board that holds a tile of exponent
 * `exp` or larger (after the spawn, as the player sees it): cells[16g..16g+15]
 * get its exponents and scores[g] the points so far. A game that ends first
 * leaves its cells at zero. */
typedef struct {
    net_t *net;
    int depth;
    int64_t scale;
    double cutoff;
    long *next, n;
    uint64_t seed;
    uint8_t *cells;
    int64_t *scores;
    const board_t *starts;   /* game g begins from starts[g] instead of two random tiles (NULL = new games) */
} collect_job_t;

static void *collect_worker(void *arg) {
    collect_job_t *j = (collect_job_t *)arg;
    search_ctx_t *c = ctx_create(j->net, j->cutoff);
    for (;;) {
        long g = __atomic_fetch_add(j->next, 1, __ATOMIC_RELAXED);
        if (g >= j->n) break;
        uint64_t rng = game_seed(j->seed, g);
        board_t b = j->starts ? j->starts[g] : spawn(spawn(0, &rng), &rng);
        int64_t sc = 0;
        ctx_new_game(c);
        while (board_scale(b) < j->scale) {
            int d = best_move(c, b, j->depth);
            if (d < 0) break;
            int r;
            b = spawn(do_move(b, d, &r), &rng);
            sc += r;
        }
        if (board_scale(b) >= j->scale)
            for (int i = 0; i < 16; i++) j->cells[16 * g + i] = (uint8_t)cell(b, i);
        j->scores[g] = sc;
    }
    ctx_free(c);
    return NULL;
}

/* `scale` is a threshold on the tiles a board holds, as for stage boundaries (see board_scale): 16384 keeps
 * the first board with a 16384 or larger, 49152 the first with a 32768 and a 16384, or larger. */
void nt_collect(void *p, long games, int depth, double cutoff, int threads, uint64_t seed, int64_t scale,
                uint8_t *cells, int64_t *scores) {
    long next = 0;
    memset(cells, 0, (size_t)games * 16);
    collect_job_t job = {(net_t *)p, depth, scale, cutoff, &next, games, seed, cells, scores, NULL};
    run_workers(collect_worker, &job, threads);
}

/* As nt_collect, but game g continues from saved board g (starts_lohi: (lo, hi) pairs). */
void nt_collect_from(void *p, const uint64_t *starts_lohi, long games, int depth, double cutoff, int threads,
                     uint64_t seed, int64_t scale, uint8_t *cells, int64_t *scores) {
    long next = 0, n = games;
    board_t *starts = unpack_boards(starts_lohi, &n);
    memset(cells, 0, (size_t)games * 16);
    if (n != games) { free(starts); return; }
    collect_job_t job = {(net_t *)p, depth, scale, cutoff, &next, games, seed, cells, scores, starts};
    run_workers(collect_worker, &job, threads);
    free(starts);
}

/* A random spawn that never ends the game when it can be avoided: uniform over
 * the (cell, tile) placements after which a move exists, else any. Used for the
 * random prefix of evaluation games: the choose policy picks moves assuming it
 * will place the tile, and plain random spawns kill it within a few hundred
 * moves; kind spawns keep the games alive yet different. */
static board_t spawn_kind(board_t b, uint64_t *rng) {
    board_t ok[32], any[32];
    int n_ok = 0, n_any = 0;
    for (int i = 0; i < 16; i++) {
        if (cell(b, i)) continue;
        for (board_t v = 1; v <= 2; v++) {
            board_t s = b | put((int)v, i);
            any[n_any++] = s;
            int alive = 0;
            for (int m = 0; m < 4 && !alive; m++) { int r; alive = do_move(s, m, &r) != s; }
            if (alive) ok[n_ok++] = s;
        }
    }
    if (n_any == 0) return b;
    uint64_t x = rng_next(rng);
    return n_ok ? ok[x % (uint64_t)n_ok] : any[x % (uint64_t)n_any];
}

/* ---------------------------------------------------- choose-mode search --- */
/* The player places every tile, so the game is a pure maximisation:
 *   MV(s, d) = max over moves of reward + AV(after, d)      (dead board: 0)
 *   AV(a, 0) = V(a)
 *   AV(a, d) = max over placements of MV(placed, d - 1), recursing only into the
 *              top-k placements ranked by MV(placed, 0)
 * depth counts placement decisions searched. */

typedef struct { board_t s; double q; } cand_t;

static double choose_mv(search_ctx_t *c, board_t s, int depth, int topk);

/* Value of the best placement on afterstate `a`; *best_s receives that board. */
static double choose_place(search_ctx_t *c, board_t a, int depth, int topk, board_t *best_s) {
    cand_t cands[32];
    int n = 0;
    for (int i = 0; i < 16; i++) {
        if (cell(a, i)) continue;
        for (board_t v = 1; v <= 2; v++) {
            cands[n].s = a | put((int)v, i);
            cands[n].q = choose_mv(c, cands[n].s, 0, topk);
            n++;
        }
    }
    if (n == 0) { *best_s = a; return 0.0; }
    int k = depth <= 1 ? 1 : (topk < n ? topk : n);
    for (int i = 0; i < k; i++) {           /* partial selection sort: best k first */
        int m = i;
        for (int j = i + 1; j < n; j++) if (cands[j].q > cands[m].q) m = j;
        cand_t t = cands[i]; cands[i] = cands[m]; cands[m] = t;
    }
    if (depth <= 1) { *best_s = cands[0].s; return cands[0].q; }
    double best = -1e300;
    for (int i = 0; i < k; i++) {
        double v = choose_mv(c, cands[i].s, depth - 1, topk);
        if (v > best) { best = v; *best_s = cands[i].s; }
    }
    return best;
}

static double choose_av(search_ctx_t *c, board_t a, int depth, int topk) {
    if (depth == 0) return net_value(c->net, a);
    tt_entry_t *e = NULL;
    if (c->tt) {
        size_t h = tt_hash(c, a);
        e = &c->tt[h];
        if (e->key == a && e->depth == depth) return e->val;
    }
    board_t dummy;
    double v = choose_place(c, a, depth, topk, &dummy);
    if (e) {
        e->key = a;
        e->depth = (uint8_t)depth;
        e->val = (float)v;
    }
    return v;
}

static double choose_mv(search_ctx_t *c, board_t s, int depth, int topk) {
    double best = 0.0;
    int any = 0;
    for (int d = 0; d < 4; d++) {
        int r;
        board_t a = do_move(s, d, &r);
        if (a == s) continue;
        double v = (double)r + choose_av(c, a, depth, topk);
        if (!any || v > best) { best = v; any = 1; }
    }
    return best;
}

static int best_choose(search_ctx_t *c, board_t b, int depth, int topk, int *cell_out, int *value) {
    int best_m = -1;
    double best_v = 0.0;
    board_t best_a = 0;
    for (int d = 0; d < 4; d++) {
        int r;
        board_t a = do_move(b, d, &r);
        if (a == b) continue;
        double v = (double)r + choose_av(c, a, depth, topk);
        if (best_m < 0 || v > best_v) { best_v = v; best_m = d; best_a = a; }
    }
    if (best_m < 0) return -1;
    board_t placed;
    choose_place(c, best_a, depth, topk, &placed);
    board_t diff = placed ^ best_a;
    int idx = 0;
    while (idx < 16 && cell(diff, idx) == 0) idx++;
    *cell_out = idx < 16 ? idx : -1;
    *value = idx < 16 ? cell(placed, idx) : 0;
    return best_m;
}

static search_ctx_t *choose_ctx(net_t *net) {
    if (!net->choose_ctx) net->choose_ctx = ctx_create(net, 0.0);
    ctx_sync(net->choose_ctx, 0.0);
    return net->choose_ctx;
}

int nt_best_choose(void *p, uint64_t lo, uint64_t hi, int depth, int topk, int *cell_out, int *value) {
    net_t *net = (net_t *)p;
    if (depth < 1) depth = 1;
    if (topk < 1) topk = 1;
    return best_choose(choose_ctx(net), mk(lo, hi), depth, topk, cell_out, value);
}

double nt_choose_value(void *p, uint64_t lo, uint64_t hi, int depth, int topk) {
    net_t *net = (net_t *)p;
    if (topk < 1) topk = 1;
    return choose_mv(choose_ctx(net), mk(lo, hi), depth < 0 ? 0 : depth, topk);
}

typedef struct {
    net_t *net;
    int depth, topk;
    long *next, n, max_moves, prefix;   /* prefix: moves with kind random spawns first, for varied games */
    uint64_t seed;
    int64_t *scores;
    int32_t *maxtiles, *moves;
} choose_job_t;

static void *choose_worker(void *arg) {
    choose_job_t *j = (choose_job_t *)arg;
    search_ctx_t *c = ctx_create(j->net, 0.0);
    for (;;) {
        long g = __atomic_fetch_add(j->next, 1, __ATOMIC_RELAXED);
        if (g >= j->n) break;
        uint64_t rng = game_seed(j->seed, g);
        board_t b = spawn(spawn(0, &rng), &rng);
        int64_t sc = 0;
        int32_t mv = 0;
        while (mv < j->max_moves) {
            int cell, value;
            int d = best_choose(c, b, j->depth, j->topk, &cell, &value);
            if (d < 0) break;
            int r;
            b = do_move(b, d, &r);
            if (mv < j->prefix) b = spawn_kind(b, &rng);
            else if (cell >= 0) b |= put(value, cell);
            sc += r;
            mv++;
        }
        j->scores[g] = sc;
        j->maxtiles[g] = max_exp(b) ? (1 << max_exp(b)) : 0;
        j->moves[g] = mv;
    }
    ctx_free(c);
    return NULL;
}

void nt_play_choose(void *p, long games, int depth, int topk, int threads, uint64_t seed, long max_moves,
                    long prefix, int64_t *scores, int32_t *maxtiles, int32_t *moves) {
    if (depth < 1) depth = 1;
    if (topk < 1) topk = 1;
    long next = 0;
    choose_job_t job = {(net_t *)p, depth, topk, &next, games, max_moves, prefix, seed, scores, maxtiles, moves};
    run_workers(choose_worker, &job, threads);
}

/* ------------------------------------------------------------ beam search --- */
/* The choose game is deterministic, so a line of play can be planned like a
 * puzzle: keep the `width` best boards, extend each by a move and a placement,
 * repeat `depth` times. An entry is scored by the rewards along its line plus
 * the best next move's reward + V(afterstate) (a dead board adds 0 and is
 * carried along unexpanded). With unlimited width this equals the full-width
 * max-max tree of the same depth. A board reached twice is kept once. Levels
 * are kept so the best line can be read back through parent links. `spread` > 0
 * caps how many survivors of a level may share a parent (from level 2 on, since
 * level 1 has only the root), so the beam covers distinct lines instead of
 * near-duplicates of the best one. */

typedef struct {
    board_t s;               /* board awaiting a move (after the placement) */
    double score;            /* cum + best next-move value */
    int64_t cum;             /* rewards collected along the line */
    int32_t parent;          /* index in the previous level */
    int8_t alive;            /* 0 when s has no legal move */
    int8_t m, cell, val;     /* the step that produced s; m = -1 for a carried dead entry */
    int16_t fours;           /* 4s placed along the line */
} beam_t;

static inline int next_value(net_t *net, board_t s, double snake, double *out) {
    double best = 0.0;
    int any = 0;
    for (int m = 0; m < 4; m++) {
        int r;
        board_t a = do_move(s, m, &r);
        if (a == s) continue;
        double v = (double)r + net_value(net, a);
        if (snake > 0.0) v += snake * snake_score(net->snake_w, a);
        if (!any || v > best) { best = v; any = 1; }
    }
    *out = best;
    return any;
}

static int beam_cmp(const void *x, const void *y) {
    const beam_t *a = (const beam_t *)x, *b = (const beam_t *)y;
    if (a->score != b->score) return a->score > b->score ? -1 : 1;
    return a->s < b->s ? -1 : (a->s > b->s ? 1 : 0);   /* boards are unique: a total order */
}

/* Writes the best line's steps to moves/cells/values (each of size `depth`) and
 * returns its length (0 if the root has no move); *score gets the line's value. */
/* tiles: bitmask of placements allowed, 1 = a 2, 2 = a 4 (3 = both). Placing only 2s
 * earns every 2+2 merge and approaches the theoretical maximum score, but the
 * 131072 needs one 4 at the very end; bit 4 charges each placed 4 the 4 points it
 * forfeits (in the ranking only). Bits 8 and 16 are handled by beam_search below.
 * max_fours: a line may place at most this many 4s (negative = no limit).
 * *alive gets whether the best line can still move at the end of the horizon. */
static int beam_search_raw(net_t *net, board_t b, int width, int depth, int spread, double snake, int tiles,
                           int max_fours, int *moves, int *cells, int *values, double *score, int *alive) {
    if (width < 1) width = 1;
    if (depth < 1) depth = 1;
    if (spread < 0) spread = 0;
    if ((tiles & 3) == 0) tiles = 3;
    size_t cap = (size_t)width * 121;            /* 4 moves x 30 placements, plus carried dead lines */
    size_t hcap = 1;
    while (hcap < 2 * cap) hcap <<= 1;
    int hbits = 0;
    while (((size_t)1 << hbits) < hcap) hbits++;
    beam_t *lev = (beam_t *)malloc(sizeof(beam_t) * (size_t)width * (size_t)(depth + 1));
    beam_t *cand = (beam_t *)malloc(sizeof(beam_t) * cap);
    board_t *seen = (board_t *)malloc(sizeof(board_t) * hcap);
    int *kids = (int *)malloc(sizeof(int) * (size_t)width);
    lev[0] = (beam_t){b, 0.0, 0, -1, 1, -1, -1, 0, 0};
    int n_cur = 1, L = 0;
    for (int d = 0; d < depth; d++) {
        beam_t *cur = lev + (size_t)d * width;
        size_t n_cand = 0;
        memset(seen, 0, sizeof(board_t) * hcap);
        for (int i = 0; i < n_cur; i++) {
            const beam_t *e = &cur[i];
            if (!e->alive) {                     /* a finished line still competes */
                if (d > 0) {
                    beam_t ne = *e;
                    ne.parent = i;
                    ne.m = -1;
                    cand[n_cand++] = ne;
                }
                continue;
            }
            for (int m = 0; m < 4; m++) {
                int r;
                board_t a = do_move(e->s, m, &r);
                if (a == e->s) continue;
                for (int c = 0; c < 16; c++) {
                    if (cell(a, c)) continue;
                    for (board_t v = 1; v <= 2; v++) {
                        if (!(tiles & (1 << (v - 1)))) continue;
                        if (v == 2 && max_fours >= 0 && e->fours >= max_fours) continue;
                        board_t s2 = a | put((int)v, c);
                        size_t h = (size_t)(hash128(s2) >> (64 - hbits));
                        while (seen[h] && seen[h] != s2) h = (h + 1) & (hcap - 1);
                        if (seen[h] == s2) continue;
                        seen[h] = s2;
                        beam_t ne;
                        ne.s = s2;
                        ne.cum = e->cum + r - ((tiles & 4) && v == 2 ? 4 : 0);
                        ne.parent = i;
                        double nv;
                        ne.alive = (int8_t)next_value(net, s2, snake, &nv);
                        ne.score = (double)ne.cum + (ne.alive ? nv : 0.0);
                        ne.m = (int8_t)m;
                        ne.cell = (int8_t)c;
                        ne.val = (int8_t)v;
                        ne.fours = (int16_t)(e->fours + (v == 2));
                        cand[n_cand++] = ne;
                    }
                }
            }
        }
        if (n_cand == 0) break;                  /* root had no move */
        qsort(cand, n_cand, sizeof(beam_t), beam_cmp);
        beam_t *nxt = lev + (size_t)(d + 1) * width;
        n_cur = 0;
        if (spread > 0 && d > 0) {
            memset(kids, 0, sizeof(int) * (size_t)width);
            for (size_t i = 0; i < n_cand && n_cur < width; i++) {
                if (kids[cand[i].parent] >= spread) continue;
                kids[cand[i].parent]++;
                nxt[n_cur++] = cand[i];
            }
        } else {
            n_cur = (int)(n_cand < (size_t)width ? n_cand : (size_t)width);
            memcpy(nxt, cand, sizeof(beam_t) * (size_t)n_cur);
        }
        L = d + 1;
        int any_alive = 0;
        for (int i = 0; i < n_cur; i++) any_alive |= lev[(size_t)L * width + i].alive;
        if (!any_alive) break;
    }
    int len = 0;
    if (L > 0) {                                 /* read the line back through the parents */
        int idx = 0;
        for (int d = L; d > 0; d--) {
            const beam_t *e = &lev[(size_t)d * width + idx];
            if (e->m >= 0) len++;
            idx = e->parent;
        }
        int k = len, idx2 = 0;
        for (int d = L; d > 0; d--) {
            const beam_t *e = &lev[(size_t)d * width + idx2];
            if (e->m >= 0) { k--; moves[k] = e->m; cells[k] = e->cell; values[k] = e->val; }
            idx2 = e->parent;
        }
        *score = lev[(size_t)L * width].score;
        *alive = lev[(size_t)L * width].alive;
    } else {
        *score = 0.0;
        *alive = 0;
    }
    free(lev);
    free(cand);
    free(seen);
    free(kids);
    return len;
}

/* Bit 8 of tiles = 2s first: plan with 2s only, and only when the best 2s-only
 * line dies within the horizon plan again with 4s allowed (bit 4 still charges
 * them). With a snake bonus and no negative values a live line always outranks a
 * dead one, so that means every 2s-only line in the beam dies. A fallback plan is
 * cut to its first step, so the next plan tries 2s again: 4s are placed only when
 * 2s cannot keep the game going.
 *
 * Bit 16 = as few 4s as possible: the fallback first looks for a line that
 * survives the horizon with a single 4, then two, and so on, before it allows any
 * number. A free fallback takes a 4 at every step it is asked, seven or eight per
 * cascade, where one is what the cascade needs. And a tile that ends the game
 * whatever it is, the last cell of a full board, is placed as a 4: the score is
 * the same, and the final board is the one the score formula is built on. */
static int beam_search(net_t *net, board_t b, int width, int depth, int spread, double snake, int tiles,
                       int *moves, int *cells, int *values, double *score) {
    int alive;
    if (!(tiles & 8))
        return beam_search_raw(net, b, width, depth, spread, snake, tiles, -1, moves, cells, values, score, &alive);
    int len = beam_search_raw(net, b, width, depth, spread, snake, 1, -1, moves, cells, values, score, &alive);
    if (len > 0 && alive) return len;
    if (tiles & 16) {
        for (int k = 1; k <= depth; k++) {
            len = beam_search_raw(net, b, width, depth, spread, snake, 3 | (tiles & 4), k, moves, cells, values, score, &alive);
            if (len > 0 && alive) return 1;
        }
    }
    len = beam_search_raw(net, b, width, depth, spread, snake, 3 | (tiles & 4), -1, moves, cells, values, score, &alive);
    if (len > 0 && (tiles & 16) && values[0] == 1) {
        int r;
        board_t a = do_move(b, moves[0], &r);
        double nv;
        if (count_empty(a) == 1 && !next_value(net, a | put(1, cells[0]), snake, &nv) &&
            !next_value(net, a | put(2, cells[0]), snake, &nv))
            values[0] = 2;
    }
    return len < 1 ? len : 1;
}

#define BEAM_MAX_DEPTH 256

int nt_beam_plan(void *p, uint64_t lo, uint64_t hi, int width, int depth, int spread, double snake, int tiles,
                 int *moves, int *cells, int *values) {
    board_t b = mk(lo, hi);
    double score;
    if (depth > BEAM_MAX_DEPTH) depth = BEAM_MAX_DEPTH;
    return beam_search((net_t *)p, b, width, depth, spread, snake, tiles, moves, cells, values, &score);
}

int nt_beam_choose(void *p, uint64_t lo, uint64_t hi, int width, int depth, int spread, double snake, int tiles,
                   int *cell_out, int *value) {
    board_t b = mk(lo, hi);
    int moves[BEAM_MAX_DEPTH], cells[BEAM_MAX_DEPTH], values[BEAM_MAX_DEPTH];
    double score;
    if (depth > BEAM_MAX_DEPTH) depth = BEAM_MAX_DEPTH;
    int len = beam_search((net_t *)p, b, width, depth, spread, snake, tiles, moves, cells, values, &score);
    if (len == 0) { *cell_out = -1; *value = 0; return -1; }
    *cell_out = cells[0];
    *value = values[0];
    return moves[0];
}

double nt_beam_value(void *p, uint64_t lo, uint64_t hi, int width, int depth, int spread, double snake, int tiles) {
    board_t b = mk(lo, hi);
    int moves[BEAM_MAX_DEPTH], cells[BEAM_MAX_DEPTH], values[BEAM_MAX_DEPTH];
    double score;
    if (depth > BEAM_MAX_DEPTH) depth = BEAM_MAX_DEPTH;
    beam_search((net_t *)p, b, width, depth, spread, snake, tiles, moves, cells, values, &score);
    return score;
}

typedef struct {
    net_t *net;
    int width, depth, stride, spread, tiles;
    double snake;
    long *next, n, max_moves, prefix;
    uint64_t seed;
    int64_t *scores;
    int32_t *maxtiles, *moves;
} beam_job_t;

static void *beam_worker(void *arg) {
    beam_job_t *j = (beam_job_t *)arg;
    int moves[BEAM_MAX_DEPTH], cells[BEAM_MAX_DEPTH], values[BEAM_MAX_DEPTH];
    for (;;) {
        long g = __atomic_fetch_add(j->next, 1, __ATOMIC_RELAXED);
        if (g >= j->n) break;
        uint64_t rng = game_seed(j->seed, g);
        board_t b = spawn(spawn(0, &rng), &rng);
        int64_t sc = 0;
        int32_t mv = 0;
        while (mv < j->max_moves) {
            double score;
            int len = beam_search(j->net, b, j->width, j->depth, j->spread, j->snake, j->tiles, moves, cells, values, &score);
            if (len == 0) break;
            int take = j->stride < len ? j->stride : len;   /* commit the first `stride` steps */
            if (mv < j->prefix) take = 1;                   /* a random spawn breaks the plan */
            for (int k = 0; k < take && mv < j->max_moves; k++) {
                int r;
                b = do_move(b, moves[k], &r);
                if (mv < j->prefix) b = spawn_kind(b, &rng);
                else b |= put(values[k], cells[k]);
                sc += r;
                mv++;
            }
        }
        j->scores[g] = sc;
        j->maxtiles[g] = max_exp(b) ? (1 << max_exp(b)) : 0;
        j->moves[g] = mv;
    }
    return NULL;
}

void nt_play_beam(void *p, long games, int width, int depth, int stride, int spread, double snake, int tiles,
                  int threads, uint64_t seed, long max_moves, long prefix, int64_t *scores, int32_t *maxtiles,
                  int32_t *moves) {
    if (stride < 1) stride = 1;
    if (depth > BEAM_MAX_DEPTH) depth = BEAM_MAX_DEPTH;
    long next = 0;
    beam_job_t job = {(net_t *)p, width, depth, stride, spread, tiles, snake, &next, games, max_moves, prefix, seed,
                      scores, maxtiles, moves};
    run_workers(beam_worker, &job, threads);
}

/* ------------------------------------------------ learning the choose game --- */
/* TD(0) on afterstates, mirroring learn_game: the policy is the choose search at
 * `depth` (1 = every placement, then every reply move) using the current weights,
 * so the value function learns the game where the player places the tiles. */

static void learn_choose_game(net_t *net, search_ctx_t *c, int depth, int topk, long max_moves, double explore,
                              const board_t *starts, long n_starts, double start_frac,
                              float alpha, float alpha_plain, uint64_t *rng,
                              int64_t *score, int32_t *maxtile, int32_t *nmoves) {
    /* late-game restarts: a fraction of games begin from a saved board, so the
     * endgame gets more than one game-over per 30k moves of training signal */
    board_t b;
    if (n_starts > 0 && start_frac > 0.0 && (double)(rng_next(rng) >> 11) * (1.0 / 9007199254740992.0) < start_frac)
        b = starts[rng_next(rng) % (uint64_t)n_starts];
    else
        b = spawn(spawn(0, rng), rng);
    board_t prev = 0;
    int have_prev = 0;
    int64_t sc = 0;
    int32_t mv = 0;
    while (mv < max_moves) {
        int cell, value;
        int d = best_choose(c, b, depth, topk, &cell, &value);
        if (d < 0) {
            if (have_prev) net_update(net, prev, 0.0f - net_value(net, prev), alpha, alpha_plain);
            break;
        }
        int r;
        board_t a = do_move(b, d, &r);
        if (have_prev) net_update(net, prev, (float)r + net_value(net, a) - net_value(net, prev), alpha, alpha_plain);
        prev = a;
        have_prev = 1;
        sc += r;
        mv++;
        /* exploration: now and then place a uniformly random tile instead of the
         * searched one, so training games leave the single line a deterministic
         * policy would otherwise replay (on-policy TD: the noisy policy is the one
         * being evaluated, which also makes the values a little more robust) */
        if (explore > 0.0 && (double)(rng_next(rng) >> 11) * (1.0 / 9007199254740992.0) < explore) {
            b = spawn(a, rng);
        } else {
            b = a;
            if (cell >= 0) b |= put(value, cell);
        }
    }
    /* stopping at max_moves is not a terminal state, so no final update there */
    *score = sc;
    *maxtile = max_exp(b) ? (1 << max_exp(b)) : 0;
    *nmoves = mv;
}

typedef struct {
    net_t *net;
    int depth, topk;
    long *next, n, max_moves;
    double explore;
    const board_t *starts;
    long n_starts;
    double start_frac;
    float alpha, alpha_plain;
    uint64_t seed;
    int64_t *scores;
    int32_t *maxtiles, *moves;
} choose_train_job_t;

static void *choose_train_worker(void *arg) {
    choose_train_job_t *j = (choose_train_job_t *)arg;
    search_ctx_t *c = ctx_create_tt(j->net, 0.0, 0);
    for (;;) {
        long g = __atomic_fetch_add(j->next, 1, __ATOMIC_RELAXED);
        if (g >= j->n) break;
        uint64_t rng = game_seed(j->seed, g);
        learn_choose_game(j->net, c, j->depth, j->topk, j->max_moves, j->explore, j->starts, j->n_starts, j->start_frac,
                          j->alpha, j->alpha_plain, &rng, &j->scores[g], &j->maxtiles[g], &j->moves[g]);
    }
    ctx_free(c);
    return NULL;
}

/* starts_lohi: n_starts boards as (lo, hi) pairs; start_frac of the games begin from one. */
void nt_train_choose(void *p, long games, int threads, float alpha, float alpha_plain, uint64_t seed,
                     int depth, int topk, long max_moves, double explore,
                     const uint64_t *starts_lohi, long n_starts, double start_frac,
                     int64_t *scores, int32_t *maxtiles, int32_t *moves) {
    net_t *net = (net_t *)p;
    if (depth < 1) depth = 1;
    if (topk < 1) topk = 1;
    board_t *starts = unpack_boards(starts_lohi, &n_starts);
    long next = 0;
    choose_train_job_t job = {net, depth, topk, &next, games, max_moves, explore, starts, n_starts, start_frac,
                              alpha, alpha_plain, seed, scores, maxtiles, moves};
    run_workers(choose_train_worker, &job, threads);
    free(starts);
    net->version++;
}

/* ------------------------------------------------------------- persistence --- */

static const char MAGIC_V1[8] = "NTUPLE01";
static const char MAGIC_V2[8] = "NTUPLE02";
static const char MAGIC_V3[8] = "NTUPLE03";
static const char MAGIC_V4[8] = "NTUPLE04";
static const char MAGIC_V5[8] = "NTUPLE05";
static const char MAGIC_V6[8] = "NTUPLE06";   /* radix-18 tables (five-bit cells) */

/* One quantity of a table as the plain array the file format holds: float `off` of every record. */
static void write_column(FILE *f, const float *t, int sh, int off, size_t n, float *buf) {
    if (sh == 0) { fwrite(t, sizeof(float), n, f); return; }
    for (size_t i = 0; i < n; i++) buf[i] = t[(i << sh) + off];
    fwrite(buf, sizeof(float), n, f);
}

/* Format 06: header (K, tc_stages, flags, n_bounds, bounds, len, orig), then per
 * stage and pattern: w; e and a for TC stages; touched bits for plain stages >= 1.
 * weights_only drops the learning state and writes every stage's table with
 * promotion applied, so the file plays identically at a third of the size.
 * Returns 0, or -1 when the file could not be written in full. */
int nt_save_ex(void *p, const char *path, int weights_only) {
    net_t *net = (net_t *)p;
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    int tc_stages = weights_only ? 0 : net->tc_stages;
    int flags = weights_only ? 0 : net->flags;
    fwrite(MAGIC_V6, 1, 8, f);
    fwrite(&net->K, sizeof(int), 1, f);
    fwrite(&tc_stages, sizeof(int), 1, f);
    fwrite(&flags, sizeof(int), 1, f);
    fwrite(&net->n_bounds, sizeof(int), 1, f);
    fwrite(net->bounds, sizeof(int64_t), MAX_STAGES, f);
    fwrite(net->len, sizeof(int), MAX_PATTERNS, f);
    fwrite(net->orig, sizeof(int), MAX_PATTERNS * MAX_LEN, f);
    float *buf = NULL;
    if ((weights_only && net->flags) || net->tc_stages > 0) {   /* scratch: baking promotion in, or one column of a record table */
        size_t largest = 0;
        for (int k = 0; k < net->K; k++) if (net->size[k] > largest) largest = net->size[k];
        buf = (float *)malloc(largest * sizeof(float));
        if (!buf) { fclose(f); return -1; }
    }
    for (int st = 0; st < net->n_stages; st++) {
        for (int k = 0; k < net->K; k++) {
            if (weights_only && st > 0 && net->flags) {
                for (uint32_t i = 0; i < net->size[k]; i++) buf[i] = entry_value(net, st, k, i);
                fwrite(buf, sizeof(float), net->size[k], f);
            } else {
                write_column(f, net->w[st][k], stage_shift(net, st), 0, net->size[k], buf);
            }
            if (!weights_only && stage_is_tc(net, st)) {
                write_column(f, net->w[st][k], 2, 1, net->size[k], buf);
                write_column(f, net->w[st][k], 2, 2, net->size[k], buf);
            }
            if (!weights_only && stage_has_bits(net, st)) fwrite(net->bits[st][k], 1, bits_bytes(net->size[k]), f);
        }
    }
    free(buf);
    int failed = ferror(f);                          /* e.g. the disk filled up */
    return (fclose(f) == 0 && !failed) ? 0 : -1;
}

static int skip_bytes(FILE *f, size_t n) { return fseek(f, (long)n, SEEK_CUR) == 0 ? 0 : -1; }

/* Formats 1-5 indexed tables with 4 bits per cell; entry `old` of an n-cell table
 * moves to this radix-18 index (entries with a digit above 15 stay zero). */
static inline uint32_t remap_old_index(uint32_t old, int n) {
    uint32_t idx = 0;
    for (int j = 0; j < n; j++) idx = idx * RADIX + ((old >> (4 * (n - 1 - j))) & 0xF);
    return idx;
}

/* Read a table of `fn` floats (NULL = skip) into float `off` of each record of dst, records of 1 << sh
 * floats; re-index when the file is old. */
static int read_table(FILE *f, float *dst, int sh, int off, size_t fn, int old, int n, float *tmp) {
    if (!dst) return skip_bytes(f, fn * sizeof(float));
    if (!old && sh == 0) return fread(dst, sizeof(float), fn, f) == fn ? 0 : -1;
    if (fread(tmp, sizeof(float), fn, f) != fn) return -1;
    for (uint32_t i = 0; i < fn; i++) dst[((size_t)(old ? remap_old_index(i, n) : i) << sh) + off] = tmp[i];
    return 0;
}

static int read_bits(FILE *f, uint8_t *dst, size_t fn, int old, int n, uint8_t *tmpb) {
    size_t nb = bits_bytes(fn);
    if (!dst) return skip_bytes(f, nb);
    if (!old) return fread(dst, 1, nb, f) == nb ? 0 : -1;
    if (fread(tmpb, 1, nb, f) != nb) return -1;
    for (uint32_t i = 0; i < fn; i++)
        if ((tmpb[i >> 3] >> (i & 7)) & 1) { uint32_t j = remap_old_index(i, n); dst[j >> 3] |= (uint8_t)(1 << (j & 7)); }
    return 0;
}

/* req_bounds/n_req: when given and the file is single-stage, its tables become
 * stage 0 of a network with those boundaries (later stages read through until
 * trained). A staged file must be loaded with no or identical boundaries.
 * tc_req: -1 keeps the file's learning mode; otherwise the number of leading
 * stages that keep temporal-coherence state (0 = plain TD everywhere, a third
 * of the memory). Reads every earlier format. */
void *nt_load_ex(const char *path, const int64_t *req_bounds, int n_req, int tc_req) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    char magic[8];
    int K, len[MAX_PATTERNS], orig[MAX_PATTERNS][MAX_LEN];
    int n_bounds = 0, f_tc_stages = 0, f_flags = 0;
    int f_e_all = 0, f_a_all = 0, f_bits_v4 = 0;   /* formats 1-4: per-file (not per-stage) layout */
    int64_t bounds[MAX_STAGES] = {0};
    if (fread(magic, 1, 8, f) != 8) { fclose(f); return NULL; }
    int v = memcmp(magic, MAGIC_V6, 8) == 0 ? 6 : memcmp(magic, MAGIC_V5, 8) == 0 ? 5 : memcmp(magic, MAGIC_V4, 8) == 0 ? 4 :
            memcmp(magic, MAGIC_V3, 8) == 0 ? 3 : memcmp(magic, MAGIC_V2, 8) == 0 ? 2 :
            memcmp(magic, MAGIC_V1, 8) == 0 ? 1 : 0;
    if (!v) { fclose(f); return NULL; }
    if (fread(&K, sizeof(int), 1, f) != 1) { fclose(f); return NULL; }
    if (v >= 5) {
        if (fread(&f_tc_stages, sizeof(int), 1, f) != 1 || fread(&f_flags, sizeof(int), 1, f) != 1) { fclose(f); return NULL; }
    } else {
        int use_tc, has_a = -1;
        if (fread(&use_tc, sizeof(int), 1, f) != 1) { fclose(f); return NULL; }
        if (v >= 3 && fread(&has_a, sizeof(int), 1, f) != 1) { fclose(f); return NULL; }
        if (v == 4 && fread(&f_bits_v4, sizeof(int), 1, f) != 1) { fclose(f); return NULL; }
        f_e_all = use_tc;
        f_a_all = has_a < 0 ? use_tc : has_a;     /* formats 1-2 stored A exactly when they stored E */
    }
    if (v >= 2 && (fread(&n_bounds, sizeof(int), 1, f) != 1 ||
                   fread(bounds, sizeof(int64_t), MAX_STAGES, f) != MAX_STAGES)) { fclose(f); return NULL; }
    if (fread(len, sizeof(int), MAX_PATTERNS, f) != MAX_PATTERNS ||
        fread(orig, sizeof(int), MAX_PATTERNS * MAX_LEN, f) != MAX_PATTERNS * MAX_LEN) { fclose(f); return NULL; }
    int file_stages = n_bounds + 1;
    if (v < 5) {
        if (v <= 2 && !f_e_all && n_bounds > 0) f_a_all = 1;   /* old plain staged nets used A as flags */
        f_tc_stages = f_e_all ? file_stages : 0;
        f_flags = (f_a_all && n_bounds > 0) || f_bits_v4;
    }
    const int64_t *target = bounds;
    int n_target = n_bounds;
    int restaged = 0;
    if (n_req > 0) {
        if (n_bounds == 0) { target = req_bounds; n_target = n_req; restaged = 1; }
        else if (n_bounds != n_req || memcmp(bounds, req_bounds, sizeof(int64_t) * n_req) != 0) { fclose(f); return NULL; }
    }
    int t_stages = n_target + 1;
    /* default: keep the file's mode; a TC file given new stages gets TC on all of them */
    int t_tc = tc_req >= 0 ? tc_req : (restaged && f_tc_stages > 0 ? t_stages : f_tc_stages);
    if (t_tc > t_stages) t_tc = t_stages;
    int t_flags = n_target > 0 && (f_flags || f_tc_stages > 0 || restaged);
    net_t *net = net_alloc(&orig[0][0], len, K, t_tc, t_flags, target, n_target);
    if (!net) { fclose(f); return NULL; }
    int old = v <= 5;                                  /* 4-bit tables: re-index while reading */
    size_t maxfn = 0;
    for (int k = 0; k < K; k++) {
        size_t fn = old ? ((size_t)1 << (4 * len[k])) : net->size[k];
        if (fn > maxfn) maxfn = fn;
    }
    float *tmp = (float *)malloc(maxfn * sizeof(float));
    uint8_t *tmpb = (uint8_t *)malloc(bits_bytes(maxfn));
    if (!tmp || !tmpb) goto fail;
    for (int st = 0; st < file_stages; st++) {
        for (int k = 0; k < K; k++) {
            size_t fn = old ? ((size_t)1 << (4 * len[k])) : net->size[k];
            int f_has_e = v >= 5 ? st < f_tc_stages : f_e_all;
            int f_has_a = v >= 5 ? st < f_tc_stages : f_a_all;
            int f_has_bits = v >= 5 ? (f_flags && st > 0 && st >= f_tc_stages) : (f_bits_v4 && st > 0);
            if (read_table(f, net->w[st][k], stage_shift(net, st), 0, fn, old, len[k], tmp)) goto fail;
            if (f_has_e && read_table(f, stage_is_tc(net, st) ? net->w[st][k] : NULL, 2, 1, fn, old, len[k], tmp)) goto fail;
            if (f_has_a) {
                if (stage_is_tc(net, st)) { if (read_table(f, net->w[st][k], 2, 2, fn, old, len[k], tmp)) goto fail; }
                else if (stage_has_bits(net, st)) {   /* keep the touched flags as bits */
                    if (fread(tmp, sizeof(float), fn, f) != fn) goto fail;
                    for (uint32_t i = 0; i < fn; i++)
                        if (tmp[i] != 0.0f) { uint32_t j = old ? remap_old_index(i, len[k]) : i; net->bits[st][k][j >> 3] |= (uint8_t)(1 << (j & 7)); }
                } else if (skip_bytes(f, fn * sizeof(float))) goto fail;
            }
            if (f_has_bits && read_bits(f, stage_has_bits(net, st) ? net->bits[st][k] : NULL, fn, old, len[k], tmpb)) goto fail;
        }
    }
    free(tmp);
    free(tmpb);
    fclose(f);
    return net;
fail:
    free(tmp);
    free(tmpb);
    fclose(f);
    nt_free(net);
    return NULL;
}
