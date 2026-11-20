    if (mode == "ga") {
        // ga inst ga <dist a,b,c,d,e> <seed> <maxgens> <islands> <pop> <maxsec> <outprefix> [seedfile [nseedisl]]
        // Island-model GA over junk subspaces J_i (vectors of C_i, stored as coordinates over the C_i basis).
        // Fitness = exact N = n - nu (GPU Lovasz rank, GF(2^32), one-sided) ; every new best re-verified on CPU GF(2^64).
        // env: MIG (migration period, default 10), NMIG (migrants, 4), PX (crossover prob 0.7), PSUB (subspace-mix share 0.3),
        //      CLONE (max individuals per N value as fraction of pop, 0.25), MEM (memetic full-slot-scan period, 0=off),
        //      TOUR (tournament size 3), PM (mutation prob 0.5)
        int dist[5]; sscanf(argv[3], "%d,%d,%d,%d,%d", &dist[0], &dist[1], &dist[2], &dist[3], &dist[4]);
        u64 seed = atoll(argv[4]); int maxg = atoi(argv[5]); int NI = atoi(argv[6]); int P = atoi(argv[7]); double maxsec = atof(argv[8]);
        std::string outp = argv[9]; const char* seedfile = argc > 10 ? argv[10] : nullptr; int nseedisl = argc > 11 ? atoi(argv[11]) : NI;
        auto envi = [](const char* k, double d) { const char* v = getenv(k); return v ? atof(v) : d; };
        int MIG = envi("MIG", 10), NMIG = envi("NMIG", 4), TOUR = envi("TOUR", 3), MEM = envi("MEM", 0);
        double PX = envi("PX", 0.7), PSUB = envi("PSUB", 0.3), CLONE = envi("CLONE", 0.25), PM = envi("PM", 0.5);
        u64 rs = splitmix(seed * 7 + 3);
        auto rnd = [&]() { rs = splitmix(rs); return rs; };
        // coordinate tables: C basis reduced mod R with labels
        Tab CT[5];
        for (int i = 0; i < 5; i++) { CT[i].clear(); for (int j = 0; j < I.B[i].r; j++) insert_lab(CT[i], I.B[i].R[j], 0);
            for (int j = 0; j < I.B[i].nc; j++) if (!insert_lab(CT[i], I.B[i].C[j], (u128)1 << j)) { fprintf(stderr, "C dependent\n"); exit(6); } }
        auto vec_of = [&](int i, uint32_t cc) { u128 v = 0; for (int j = 0; j < I.B[i].nc; j++) if (cc >> j & 1) v ^= I.B[i].C[j]; return v; };
        auto coord_of = [&](int i, u128 v, bool& ok) { u128 lab = 0; u128 r = reduce_lab(CT[i], v, lab); ok = (r == 0); return (uint32_t)lab; };
        struct Ind { uint32_t c[5][8]; int nu, n, N; u64 h; int age; };
        auto canon = [&](Ind& x) {
            u64 h = 1469598103934665603ULL;
            for (int i = 0; i < 5; i++) {
                if (dist[i] == 2) {
                    uint32_t a = x.c[i][0], b = x.c[i][1];
                    uint32_t S[3] = { a, b, a ^ b }; uint32_t b1 = 0; for (int t = 0; t < 3; t++) if (S[t] > b1) b1 = S[t];
                    if (b1 && a && b && a != b) { int tb = 31 - __builtin_clz(b1); uint32_t b2 = 0; for (int t = 0; t < 3; t++) if (!(S[t] >> tb & 1)) b2 = S[t];
                        int t2 = 31 - __builtin_clz(b2); if (b1 >> t2 & 1) b1 ^= b2; x.c[i][0] = b1; x.c[i][1] = b2; }
                } else if (dist[i] > 2) { std::sort(x.c[i], x.c[i] + dist[i]); }
                for (int t = 0; t < dist[i]; t++) h = (h ^ x.c[i][t]) * 1099511628211ULL;
                h = (h ^ 0xabcdef) * 1099511628211ULL;
            }
            x.h = h;
        };
        auto randc = [&](int i) { uint32_t m = (1u << I.B[i].nc) - 1; uint32_t c; do { c = (uint32_t)rnd() & m; } while (!c); return c; };
        auto to_cfg = [&](const Ind& x, Config& c) { for (int i = 0; i < 5; i++) { c.nj[i] = dist[i]; for (int t = 0; t < dist[i]; t++) c.J[i][t] = vec_of(i, x.c[i][t]); } };
        auto ind_str = [&](const Ind& x) { Config c; to_cfg(x, c); return cfg_str(c); };
        Gpu G; const int GB = 2048; const int DWG = 16000; bool CPUONLY = getenv("CPUONLY") != nullptr; if (!CPUONLY) G.init(GB, 416, DWG, 1);
        long nevals = 0;
        auto evaluate = [&](std::vector<Ind>& v) {
            int NC = v.size();
            if (CPUONLY) {
#pragma omp parallel for schedule(dynamic, 4) num_threads(6)
                for (int q = 0; q < NC; q++) { Config c; to_cfg(v[q], c); int n; int nu = cpu_eval(I, c, &n); v[q].nu = nu; v[q].n = n; v[q].N = n - nu; }
                nevals += NC; return;
            }
            for (int base = 0; base < NC; base += GB) {
                int nb = std::min(GB, NC - base);
#pragma omp parallel for schedule(dynamic, 8) num_threads(6)
                for (int q = 0; q < nb; q++) {
                    Config c; to_cfg(v[base + q], c); BState S[5]; int off[5], n; full_state(I, c, S, off, n);
                    int nw = emit_all(S, 31, 0, G.h_dyn + (size_t)q * G.dstride);
                    if (nw > (int)G.dstride) { fprintf(stderr, "DW overflow %d\n", nw); exit(4); }
                    G.h_dcount[q] = nw; G.h_ns[q] = n; for (int i = 0; i < 5; i++) G.h_offs[5 * q + i] = off[i];
                }
                G.run(nb, 0, rnd());
                for (int q = 0; q < nb; q++) { Ind& x = v[base + q]; x.nu = G.h_ranks[q] / 2; x.n = G.h_ns[q]; x.N = x.n - x.nu; }
                nevals += nb;
            }
        };
        // ---- init islands ----
        std::vector<std::vector<Ind>> isl(NI);
        std::vector<Ind> seeds;
        if (seedfile) {
            FILE* f = fopen(seedfile, "r"); char line[8192];
            while (fgets(line, sizeof line, f)) { if (line[0] == '#' || line[0] == '\n') continue; Config c; parse_config(line, c); Ind x; bool okall = true;
                for (int i = 0; i < 5; i++) for (int t = 0; t < dist[i]; t++) { bool ok = true; x.c[i][t] = t < c.nj[i] ? coord_of(i, c.J[i][t], ok) : randc(i); if (!ok || !x.c[i][t]) { x.c[i][t] = randc(i); okall = false; } }
                x.age = 0; canon(x); seeds.push_back(x); if (!okall) fprintf(stderr, "seed with out-of-C / missing vectors (randomised)\n"); }
            fclose(f); fprintf(stderr, "%zu seeds\n", seeds.size());
        }
        for (int r = 0; r < NI; r++) {
            for (int p = 0; p < P; p++) { Ind x; for (int i = 0; i < 5; i++) for (int t = 0; t < dist[i]; t++) x.c[i][t] = randc(i); x.age = 0; canon(x); isl[r].push_back(x); }
            if (!seeds.empty() && r < nseedisl) { for (size_t s = 0; s < seeds.size() && s < (size_t)P; s++) isl[r][s] = seeds[(s + r) % seeds.size()]; }
        }
        { std::vector<Ind> all; for (auto& v : isl) all.insert(all.end(), v.begin(), v.end()); evaluate(all); int z = 0; for (auto& v : isl) for (auto& x : v) x = all[z++]; }
        FILE* fo = fopen((outp + ".log").c_str(), "a");
        fprintf(fo, "# ga dist %s seed %llu islands %d pop %d MIG %d NMIG %d PX %.2f PSUB %.2f CLONE %.2f PM %.2f MEM %d CAP %d\n", argv[3], (unsigned long long)seed, NI, P, MIG, NMIG, PX, PSUB, CLONE, PM, MEM, CAP); fflush(fo);
        Ind best; best.N = 1 << 30; best.nu = 0;
        double t0 = omp_get_wtime();
        auto better = [](const Ind& a, const Ind& b) { return a.N < b.N || (a.N == b.N && a.nu > b.nu); };
        auto note_best = [&](const Ind& x, int gen) {
            if (!better(x, best)) return;
            Config c; to_cfg(x, c); int n2; int chk = cpu_eval(I, c, &n2);
            best = x; best.nu = chk; best.n = n2; best.N = n2 - chk;
            fprintf(fo, "BEST gen %d evals %ld t %.0fs gpu_nu %d cpu_nu %d n %d N %d %s\n", gen, nevals, omp_get_wtime() - t0, x.nu, chk, n2, n2 - chk, cfg_str(c).c_str()); fflush(fo);
        };
        for (auto& v : isl) for (auto& x : v) note_best(x, 0);
        auto select = [&](std::vector<Ind>& pop) -> Ind& { int b = rnd() % pop.size(); for (int t = 1; t < TOUR; t++) { int c = rnd() % pop.size(); if (better(pop[c], pop[b])) b = c; } return pop[b]; };
        auto span_elem = [&](const uint32_t* c, int d) { uint32_t m; do { m = (uint32_t)(rnd() & ((1u << d) - 1)); } while (!m); uint32_t v = 0; for (int t = 0; t < d; t++) if (m >> t & 1) v ^= c[t]; return v; };
        int gen = 0; long ncross = 0, ncrossimp = 0;
        for (gen = 1; gen <= maxg && omp_get_wtime() - t0 < maxsec; gen++) {
            std::vector<Ind> kids; std::vector<int> kisl, kx;
            for (int r = 0; r < NI; r++) for (int p = 0; p < P; p++) {
                Ind& A = select(isl[r]); Ind ch = A; int xover = 0;
                if ((rnd() % 1000) < PX * 1000) {
                    Ind& B = select(isl[r]); xover = 1;
                    bool sub = (rnd() % 1000) < PSUB * 1000;
                    int took = 0;
                    for (int i = 0; i < 5; i++) {
                        if (!dist[i]) continue;
                        if (sub && dist[i] >= 2) { ch.c[i][0] = span_elem(A.c[i], dist[i]); ch.c[i][1] = span_elem(B.c[i], dist[i]); for (int t = 2; t < dist[i]; t++) ch.c[i][t] = (rnd() & 1) ? A.c[i][t] : B.c[i][t]; }
                        else if (rnd() & 1) { for (int t = 0; t < dist[i]; t++) ch.c[i][t] = B.c[i][t]; took++; }
                    }
                }
                if (!xover || (rnd() % 1000) < PM * 1000) {
                    int nm = 1 + (rnd() % 4 == 0);
                    for (int m = 0; m < nm; m++) {
                        int i; do { i = rnd() % 5; } while (!dist[i]); int t = rnd() % dist[i];
                        int op = rnd() % 4;
                        if (op == 0) ch.c[i][t] = randc(i);
                        else if (op == 1) ch.c[i][t] ^= 1u << (rnd() % I.B[i].nc);
                        else if (op == 2) { ch.c[i][t] ^= 1u << (rnd() % I.B[i].nc); ch.c[i][t] ^= 1u << (rnd() % I.B[i].nc); }
                        else { // borrow a vector from another island's best block (cross-island block exchange)
                            int r2 = rnd() % NI; Ind& D = isl[r2][0]; ch.c[i][t] = D.c[i][rnd() % dist[i]]; }
                        if (!ch.c[i][t]) ch.c[i][t] = randc(i);
                    }
                }
                ch.age = 0; canon(ch); kids.push_back(ch); kisl.push_back(r); kx.push_back(xover);
            }
            evaluate(kids);
            for (size_t q = 0; q < kids.size(); q++) { note_best(kids[q], gen); }
            // memetic: full single-slot scan of island best
            if (MEM > 0 && gen % MEM == 0) {
                for (int r = 0; r < NI; r++) {
                    Ind x = isl[r][0]; int i; do { i = rnd() % 5; } while (!dist[i]); int t = rnd() % dist[i];
                    Config c; to_cfg(x, c); ScanRes res; scan_slot(I, c, i, t, G, res, rnd(), false); nevals += res.nu.size();
                    int mx = -1, cnt = 0; for (size_t q = 0; q < res.nu.size(); q++) { if (res.nu[q] > mx) { mx = res.nu[q]; cnt = 0; } if (res.nu[q] == mx) cnt++; }
                    int pick = rnd() % cnt, seen = 0; uint32_t cc = 0; for (size_t q = 0; q < res.nu.size(); q++) if (res.nu[q] == mx) { if (seen++ == pick) { cc = res.c[q]; break; } }
                    Ind y = x; y.c[i][t] = cc; canon(y); std::vector<Ind> one{y}; evaluate(one); y = one[0]; note_best(y, gen);
                    kids.push_back(y); kisl.push_back(r); kx.push_back(0);
                }
            }
            // replacement per island: (mu + lambda), phenotype dedupe, clone cap per N value
            for (int r = 0; r < NI; r++) {
                std::vector<Ind> pool = isl[r]; for (auto& x : pool) x.age++;
                for (size_t q = 0; q < kids.size(); q++) if (kisl[q] == r) pool.push_back(kids[q]);
                std::stable_sort(pool.begin(), pool.end(), [&](const Ind& a, const Ind& b) { if (a.N != b.N) return a.N < b.N; if (a.nu != b.nu) return a.nu > b.nu; return a.age < b.age; });
                std::vector<Ind> np; std::vector<u64> seen; std::vector<Ind> spill; std::map<int, int> cnt; int cap = std::max(1, (int)(CLONE * P));
                for (auto& x : pool) { if (std::find(seen.begin(), seen.end(), x.h) != seen.end()) continue; seen.push_back(x.h);
                    if (cnt[x.N] >= cap) { spill.push_back(x); continue; } cnt[x.N]++; np.push_back(x); if ((int)np.size() >= P) break; }
                for (auto& x : spill) { if ((int)np.size() >= P) break; np.push_back(x); }
                std::stable_sort(np.begin(), np.end(), [&](const Ind& a, const Ind& b) { return better(a, b); });
                isl[r] = np;
            }
            for (size_t q = 0; q < kids.size(); q++) if (kx[q]) { ncross++; }
            // migration: ring, top NMIG of island r replace the worst of island r+1
            if (MIG > 0 && gen % MIG == 0 && NI > 1) {
                std::vector<std::vector<Ind>> mig(NI); for (int r = 0; r < NI; r++) for (int m = 0; m < NMIG && m < (int)isl[r].size(); m++) mig[r].push_back(isl[r][m]);
                for (int r = 0; r < NI; r++) { auto& dst = isl[(r + 1) % NI]; int w = dst.size() - 1;
                    for (auto& x : mig[r]) { bool dup = false; for (auto& y : dst) if (y.h == x.h) { dup = true; break; } if (!dup && w >= 0) dst[w--] = x; }
                    std::stable_sort(dst.begin(), dst.end(), [&](const Ind& a, const Ind& b) { return better(a, b); }); }
            }
            if (gen % 10 == 0 || gen == 1) {
                fprintf(fo, "gen %d evals %ld t %.0fs best N %d nu %d | islands:", gen, nevals, omp_get_wtime() - t0, best.N, best.nu);
                for (int r = 0; r < NI; r++) { int nb = 0; for (auto& x : isl[r]) if (x.N == isl[r][0].N) nb++; fprintf(fo, " %d(x%d,med %d)", isl[r][0].N, nb, isl[r][P / 2].N); }
                fprintf(fo, "\n"); fflush(fo);
            }
        }
        fprintf(fo, "FINAL gens %d evals %ld t %.0fs N %d nu %d n %d capskip %ld %s\n", gen - 1, nevals, omp_get_wtime() - t0, best.N, best.nu, best.n, g_capskip, ind_str(best).c_str());
        // dump island elites
        FILE* fe = fopen((outp + "_elite.txt").c_str(), "w"); for (int r = 0; r < NI; r++) for (int p = 0; p < (int)isl[r].size(); p++) fprintf(fe, "# isl %d N %d nu %d\n%s\n", r, isl[r][p].N, isl[r][p].nu, ind_str(isl[r][p]).c_str()); fclose(fe);
        fclose(fo); printf("FINAL N %d nu %d evals %ld\n", best.N, best.nu, nevals);
        return 0;
    }
    if (mode == "capstat") {
        // capstat <cfgfile>: per config: histogram of kernel-intersection dims for cross/same-block key pairs (how many exceed CAP)
        FILE* f = fopen(argv[3], "r"); char line[8192];
        while (fgets(line, sizeof line, f)) { if (line[0] == '#' || line[0] == '\n') continue; Config c; parse_config(line, c); BState S[5]; int off[5], n; full_state(I, c, S, off, n);
            int hc[40] = {0}, hs[40] = {0};
            for (int a = 0; a < 5; a++) for (int xa = 1; xa < 8; xa++) for (int b = a; b < 5; b++) for (int xb = (b == a ? xa + 1 : 1); xb < 8; xb++) {
                u64 Iv[40]; int d = intersect35(S[a].K[xa], S[a].kd[xa], S[b].K[xb], S[b].kd[xb], Iv); if (a == b) hs[d]++; else hc[d]++; }
            printf("cross:"); for (int d = 0; d < 40; d++) if (hc[d]) printf(" %d:%d", d, hc[d]); printf(" | same:"); for (int d = 0; d < 40; d++) if (hs[d]) printf(" %d:%d", d, hs[d]); printf("\n"); }
        return 0;
    }
