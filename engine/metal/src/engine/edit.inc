// metal/src/engine/edit.inc - --edit-proj FILE (opt-in, Metal): rank-1 projections on sublayer outputs, the runtime form of a weight-space edit
// W <- (I - alpha u u^T) W over every output matrix of a sublayer (o_proj / ssm_out, or the routed + shared experts' down projections), so a
// direction can be searched without rewriting the GGUF.  Included by window.cpp.
//
// FILE: one site per line, "LAYER SUB ALPHA VECTOR.f32" (SUB: attn | ffn; VECTOR.f32: n_embd float32, made unit length here; a relative path
// is read beside FILE); several lines at one site run in file order.  '#' starts a comment.  Absent: nothing here runs.

namespace {
std::string g_edit_path;   // --edit-proj
}  // namespace

void edit_proj_set(const char* path) { g_edit_path = path ? path : ""; }

bool Window::edit_open(std::string& err) {
    if (g_edit_path.empty()) return true;
    std::ifstream f(g_edit_path);
    if (!f) { err = "edit-proj: cannot open " + g_edit_path; return false; }
    const std::string dir = g_edit_path.find('/') == std::string::npos ? "." : g_edit_path.substr(0, g_edit_path.rfind('/'));
    struct Line { int l, sub; float alpha; std::vector<float> u; };
    std::vector<Line> lines;
    std::string s;
    while (std::getline(f, s)) {
        if (const size_t h = s.find('#'); h != std::string::npos) s.resize(h);
        std::istringstream in(s);
        Line x;
        std::string sub, vec;
        if (!(in >> x.l)) continue;
        if (!(in >> sub >> x.alpha >> vec) || (sub != "attn" && sub != "ffn") || x.l < 0 || x.l >= G_NL || !std::isfinite(x.alpha)) {
            err = "edit-proj: bad line '" + s + "' (LAYER attn|ffn ALPHA VECTOR.f32)";
            return false;
        }
        x.sub = sub == "ffn";
        const std::string vp = vec[0] == '/' ? vec : dir + "/" + vec;
        std::ifstream vf(vp, std::ios::binary);
        x.u.resize(N);
        if (!vf || !vf.read((char*) x.u.data(), (std::streamsize) N * 4) || vf.peek() != EOF) { err = "edit-proj: " + vp + " is not " + std::to_string(N) + " float32"; return false; }
        double nn = 0;
        for (float v : x.u) nn += (double) v * v;
        if (!(nn > 0) || !std::isfinite(nn)) { err = "edit-proj: " + vp + " has no direction"; return false; }
        for (float& v : x.u) v = (float) (v / std::sqrt(nn));
        lines.push_back(std::move(x));
    }
    if (lines.empty()) { err = "edit-proj: " + g_edit_path + " names no site"; return false; }
    std::stable_sort(lines.begin(), lines.end(), [](const Line& a, const Line& b) { return a.l * 2 + a.sub < b.l * 2 + b.sub; });
    std::vector<float> U, A;
    for (const Line& x : lines) {
        EditSite& e = edit_sites_[x.l * 2 + x.sub];
        if (e.k == 0) e.off = (uint32_t) U.size();
        ++e.k;
        U.insert(U.end(), x.u.begin(), x.u.end());
        A.push_back(x.alpha);
    }
    edit_u_ = cx_->alloc(U.size() * 4);
    std::memcpy(edit_u_.ptr, U.data(), U.size() * 4);
    edit_a_ = cx_->alloc(A.size() * 4);
    std::memcpy(edit_a_.ptr, A.data(), A.size() * 4);
    edit_lib_ = cx_->compile(strata_metal::lib_edit(engine_msl_dir()).files, strata_metal::lib_edit(engine_msl_dir()).prelude);
    if (edit_lib_ < 0) { err = "edit-proj: edit.metal did not compile"; return false; }
    std::fprintf(stderr, "strata metal: edit-proj %s: %zu directions at %zu sites\n", g_edit_path.c_str(), lines.size(), edit_sites_.size());
    return true;
}

void Window::edit_apply(std::vector<mtl::Dispatch>& ds, int l, int sub, const mtl::Buffer& y, int ntok) {
    if (edit_sites_.empty()) return;
    const auto it = edit_sites_.find(l * 2 + sub);
    if (it == edit_sites_.end()) return;
    struct { uint32_t n, k, row_stride, u_off; } a{(uint32_t) N, it->second.k, (uint32_t) N, it->second.off};
    mtl::Dispatch d;
    d.p = P(edit_lib_, "edit_proj", {}, "edit_proj");
    d.args = {mtl::Arg::B(y), mtl::Arg::B(edit_u_), mtl::Arg::B(edit_a_), mtl::Arg::V(a)};
    d.grid[0] = (uint32_t) ntok;
    d.tg[0] = 256;
    nb_ = false;
    push(ds, d);
}
