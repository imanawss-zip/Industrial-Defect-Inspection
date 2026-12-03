// Runs every C++ fundamentals experiment and writes real measurements + visualisations to
// experiments/fundamentals/ (Requirements 3-6, 9 activation behaviour):
//   SVD low-rank reconstruction of a real NEU image, matrix heatmaps, 2D convolution feature maps
//   (validated against cv::filter2D), a 3D convolution over an image stack, activation curves,
//   a from-scratch MLP trained on NEU images with BatchGD/SGD/Momentum/Nesterov and ablations of
//   initialisation, normalisation, L2 regularisation, augmentation and over-fitting,
//   and the Hebbian / Oja / competitive / perceptron / RBM learning-rule traces.
//   fundamentals_demo [--root <project root>] [--epochs N]
#include "learning_rules.hpp"
#include "linalg.hpp"
#include "network.hpp"

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>

namespace fs = std::filesystem;
using namespace fundamentals;

static const std::vector<std::string> kClasses = {"crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"};

static Matrix to_matrix(const cv::Mat& g) {
    Matrix m(g.rows, Vec(g.cols));
    for (int y = 0; y < g.rows; ++y) for (int x = 0; x < g.cols; ++x) m[y][x] = g.at<uchar>(y, x) / 255.0;
    return m;
}
static cv::Mat to_image(const Matrix& m, bool colormap = false, int scale = 1) {
    cv::Mat f(static_cast<int>(m.size()), static_cast<int>(m[0].size()), CV_64F);
    for (int y = 0; y < f.rows; ++y) for (int x = 0; x < f.cols; ++x) f.at<double>(y, x) = m[y][x];
    cv::Mat u8;
    cv::normalize(f, u8, 0, 255, cv::NORM_MINMAX, CV_8U);
    if (scale > 1) cv::resize(u8, u8, {}, scale, scale, cv::INTER_NEAREST);
    if (colormap) cv::applyColorMap(u8, u8, cv::COLORMAP_VIRIDIS);
    else cv::cvtColor(u8, u8, cv::COLOR_GRAY2BGR);
    return u8;
}
static cv::Mat titled(const cv::Mat& img, const std::string& t) {
    cv::Mat out(img.rows + 26, img.cols, CV_8UC3, cv::Scalar(30, 22, 14));
    img.copyTo(out(cv::Rect(0, 26, img.cols, img.rows)));
    cv::putText(out, t, {4, 18}, cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(197, 211, 34), 1, cv::LINE_AA);
    return out;
}
static cv::Mat hrow(const std::vector<cv::Mat>& v) {
    cv::Mat out;
    std::vector<cv::Mat> padded;
    int h = 0;
    for (const auto& m : v) h = std::max(h, m.rows);
    for (const auto& m : v) {
        cv::Mat p;
        cv::copyMakeBorder(m, p, 4, 4 + h - m.rows, 4, 4, cv::BORDER_CONSTANT, cv::Scalar(20, 16, 10));
        padded.push_back(p);
    }
    cv::hconcat(padded, out);
    return out;
}

int main(int argc, char** argv) {
    fs::path root = fs::current_path();
    int epochs = 40;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--root") root = argv[++i];
        else if (std::string(argv[i]) == "--epochs") epochs = std::stoi(argv[++i]);
    }
    const fs::path out = root / "experiments" / "fundamentals";
    fs::create_directories(out);
    const fs::path neu = root / "datasets" / "NEU-DET";
    if (!fs::is_directory(neu)) { std::cerr << "NEU-DET not found under " << neu << "\n"; return 1; }
    std::ostringstream summary;
    summary << "{";

    // ---------------------------------------------------------------- SVD on a real image
    {
        const cv::Mat g = cv::imread((neu / "train/images/scratches/scratches_1.jpg").string(), cv::IMREAD_GRAYSCALE);
        cv::Mat small;
        cv::resize(g, small, {100, 100}, 0, 0, cv::INTER_AREA);
        const Matrix a = to_matrix(small);
        const auto t0 = std::chrono::steady_clock::now();
        const SVDResult s = svd(a);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::vector<cv::Mat> tiles = {titled(to_image(a, false, 2), "original 100x100")};
        std::ostringstream errs;
        for (size_t r : {1, 5, 15, 40}) {
            const Matrix rec = reconstruct(s, r);
            const double rel = frobenius(subtract(rec, a)) / frobenius(a);
            tiles.push_back(titled(to_image(rec, false, 2), "rank " + std::to_string(r) + "  err " + cv::format("%.3f", rel)));
            errs << (r == 1 ? "" : ",") << "\"rank_" << r << "\":" << rel;
        }
        cv::imwrite((out / "svd_low_rank_neu.png").string(), hrow(tiles));
        std::ofstream sv(out / "svd_singular_values.csv");
        sv << "index,singular_value\n";
        for (size_t i = 0; i < s.S.size(); ++i) sv << i + 1 << "," << s.S[i] << "\n";
        summary << "\"svd\":{\"matrix\":\"100x100 NEU scratches_1 grayscale\",\"seconds\":" << ms / 1000 << ",\"relative_error\":{" << errs.str()
                << "},\"reconstruction_error_full_rank\":" << frobenius(subtract(reconstruct(s, 100), a)) << "}";
        // Heatmaps of a random matrix, its Gram matrix and broadcasting example
        Matrix r(12, Vec(8));
        cv::RNG rng(3);
        for (auto& row : r) for (auto& v : row) v = rng.uniform(-1.0, 1.0);
        const Matrix gram = matmul(transpose(r), r);
        cv::imwrite((out / "matrix_heatmaps.png").string(),
                    hrow({titled(to_image(r, true, 20), "A (12x8)"), titled(to_image(gram, true, 20), "A^T A (8x8)"),
                          titled(to_image(reconstruct(svd(r), 2), true, 20), "rank-2 A")}));
        std::cout << "[svd] done in " << ms << " ms\n";
    }

    // ---------------------------------------------------------------- 2D convolution
    {
        const cv::Mat g = cv::imread((neu / "train/images/crazing/crazing_1.jpg").string(), cv::IMREAD_GRAYSCALE);
        const Matrix a = to_matrix(g);
        const std::vector<std::pair<std::string, Matrix>> kernels = {
            {"sobel_x", {{-1, 0, 1}, {-2, 0, 2}, {-1, 0, 1}}},
            {"sobel_y", {{-1, -2, -1}, {0, 0, 0}, {1, 2, 1}}},
            {"laplacian", {{0, 1, 0}, {1, -4, 1}, {0, 1, 0}}},
            {"gaussian", {{1 / 16.0, 2 / 16.0, 1 / 16.0}, {2 / 16.0, 4 / 16.0, 2 / 16.0}, {1 / 16.0, 2 / 16.0, 1 / 16.0}}}};
        std::vector<cv::Mat> tiles = {titled(to_image(a), "input crazing_1")};
        double worst = 0;
        for (const auto& [n, k] : kernels) {
            const Matrix o = conv2d(a, k, 1, 1);
            cv::Mat src(g.rows, g.cols, CV_64F), ref, kk(3, 3, CV_64F);
            for (int y = 0; y < g.rows; ++y) for (int x = 0; x < g.cols; ++x) src.at<double>(y, x) = a[y][x];
            for (int y = 0; y < 3; ++y) for (int x = 0; x < 3; ++x) kk.at<double>(y, x) = k[y][x];
            cv::filter2D(src, ref, CV_64F, kk, {-1, -1}, 0, cv::BORDER_CONSTANT);
            for (int y = 0; y < g.rows; ++y) for (int x = 0; x < g.cols; ++x) worst = std::max(worst, std::abs(ref.at<double>(y, x) - o[y][x]));
            tiles.push_back(titled(to_image(o, true), n));
        }
        const Matrix strided = conv2d(a, kernels[0].second, 2, 1);
        tiles.push_back(titled(to_image(strided, true, 2), "sobel_x stride 2"));
        cv::imwrite((out / "conv2d_feature_maps.png").string(), hrow(tiles));
        summary << ",\"conv2d\":{\"max_abs_diff_vs_opencv_filter2D\":" << worst << ",\"stride2_output\":\"" << strided.size() << "x"
                << strided[0].size() << "\"}";
        std::cout << "[conv2d] max |diff| vs cv::filter2D = " << worst << "\n";
    }

    // ---------------------------------------------------------------- 3D convolution
    {
        Volume vol;
        for (int i = 1; i <= 6; ++i) {
            cv::Mat g = cv::imread((neu / ("train/images/scratches/scratches_" + std::to_string(i) + ".jpg")).string(), cv::IMREAD_GRAYSCALE);
            cv::resize(g, g, {64, 64}, 0, 0, cv::INTER_AREA);
            vol.push_back(to_matrix(g));
        }
        // 3x3x3 kernel: depth difference of 3x3 means (temporal/depth edge detector)
        const Matrix mean3 = {{1 / 9.0, 1 / 9.0, 1 / 9.0}, {1 / 9.0, 1 / 9.0, 1 / 9.0}, {1 / 9.0, 1 / 9.0, 1 / 9.0}};
        Matrix neg = mean3;
        for (auto& r : neg) for (auto& v : r) v = -v;
        const Matrix zero(3, Vec(3, 0.0));
        const Volume k = {neg, zero, mean3};
        const Volume o = conv3d(vol, k, 1, 1);
        std::vector<cv::Mat> in_tiles, out_tiles;
        for (size_t i = 0; i < vol.size(); ++i) in_tiles.push_back(titled(to_image(vol[i], false, 2), "slice " + std::to_string(i)));
        for (size_t i = 0; i < o.size(); ++i) out_tiles.push_back(titled(to_image(o[i], true, 2), "out " + std::to_string(i)));
        cv::Mat grid;
        cv::vconcat(hrow(in_tiles), hrow(out_tiles), grid);
        cv::imwrite((out / "conv3d_volume.png").string(), grid);
        summary << ",\"conv3d\":{\"input\":\"6x64x64\",\"kernel\":\"3x3x3\",\"padding\":1,\"output_depth\":" << o.size() << "}";
        std::cout << "[conv3d] output depth " << o.size() << "\n";
    }

    // ---------------------------------------------------------------- activations
    {
        std::ofstream f(out / "activations.csv");
        f << "x,step,sigmoid,tanh,relu,d_sigmoid,d_tanh\n";
        cv::Mat plot(300, 520, CV_8UC3, cv::Scalar(30, 22, 14));
        auto px = [](double x) { return static_cast<int>(260 + x * 40); };
        auto py = [](double y) { return static_cast<int>(150 - y * 100); };
        cv::line(plot, {0, py(0)}, {519, py(0)}, cv::Scalar(80, 80, 80));
        cv::line(plot, {px(0), 0}, {px(0), 299}, cv::Scalar(80, 80, 80));
        const std::vector<std::pair<cv::Scalar, int>> styles = {{{200, 200, 200}, 0}, {{197, 211, 34}, 1}, {{80, 170, 255}, 2}, {{120, 230, 120}, 3}};
        std::vector<std::vector<cv::Point>> lines(4);
        for (int i = 0; i <= 600; ++i) {
            const double x = -6 + i * 0.02;
            const double s = sigmoid(x), t = std::tanh(x), r = std::max(0.0, x);
            f << x << "," << step(x) << "," << s << "," << t << "," << r << "," << s * (1 - s) << "," << 1 - t * t << "\n";
            lines[0].push_back({px(x), py(step(x))});
            lines[1].push_back({px(x), py(s)});
            lines[2].push_back({px(x), py(t)});
            lines[3].push_back({px(x), py(std::min(r, 1.4))});
        }
        const char* names[] = {"step", "sigmoid", "tanh", "ReLU"};
        for (int i = 0; i < 4; ++i) {
            cv::polylines(plot, lines[i], false, styles[i].first, 2, cv::LINE_AA);
            cv::putText(plot, names[i], {10, 20 + 18 * i}, cv::FONT_HERSHEY_SIMPLEX, 0.5, styles[i].first, 1, cv::LINE_AA);
        }
        cv::imwrite((out / "activations.png").string(), plot);
    }

    // ---------------------------------------------------------------- MLP on real NEU images
    {
        const int side = 24;
        auto load = [&](const std::string& split, Matrix& x, std::vector<int>& y, std::vector<int>* fold) {
            for (size_t c = 0; c < kClasses.size(); ++c) {
                std::vector<fs::path> files;
                for (const auto& e : fs::directory_iterator(neu / split / "images" / kClasses[c])) files.push_back(e.path());
                std::sort(files.begin(), files.end());
                for (size_t i = 0; i < files.size(); ++i) {
                    cv::Mat g = cv::imread(files[i].string(), cv::IMREAD_GRAYSCALE);
                    cv::resize(g, g, {side, side}, 0, 0, cv::INTER_AREA);
                    Vec v(side * side);
                    for (int k = 0; k < side * side; ++k) v[k] = g.data[k] / 255.0;
                    x.push_back(std::move(v));
                    y.push_back(static_cast<int>(c));
                    if (fold) fold->push_back(i % 7 == 0);   // ~15% validation, deterministic
                }
            }
        };
        Matrix all, test;
        std::vector<int> yall, ytest, fold;
        load("train", all, yall, &fold);
        load("validation", test, ytest, nullptr);
        Matrix xtr, xva;
        std::vector<int> ytr, yva;
        for (size_t i = 0; i < all.size(); ++i) (fold[i] ? xva : xtr).push_back(all[i]), (fold[i] ? yva : ytr).push_back(yall[i]);
        Standardizer sd;
        sd.fit(xtr);
        const Matrix ztr = sd.transform(xtr), zva = sd.transform(xva), zte = sd.transform(test);
        std::cout << "[mlp] train " << xtr.size() << " val " << xva.size() << " test " << test.size() << " features " << side * side << "\n";

        struct Run { std::string name; Hyperparameters hp; Init init; bool normalize; double train_fraction; };
        auto base = [&]() { Hyperparameters h; h.method = Method::Momentum; h.learning_rate = 0.01; h.batch_size = 32; h.epochs = epochs; h.l2 = 1e-4; return h; };
        std::vector<Run> runs;
        for (auto m : {Method::BatchGD, Method::SGD, Method::Momentum, Method::Nesterov}) {
            Hyperparameters h = base();
            h.method = m;
            h.l2 = 0;
            if (m == Method::BatchGD) h.learning_rate = 0.1;
            if (m == Method::SGD) h.learning_rate = 0.05;
            runs.push_back({std::string("optimizer_") + name(m), h, Init::Xavier, true, 1.0});
        }
        for (auto i : {Init::SmallNormal, Init::Xavier, Init::He}) runs.push_back({std::string("init_") + name(i), base(), i, true, 1.0});
        runs.push_back({"no_normalization", base(), Init::Xavier, false, 1.0});
        { Hyperparameters h = base(); h.l2 = 0; runs.push_back({"reg_none", h, Init::Xavier, true, 1.0}); }
        { Hyperparameters h = base(); h.l2 = 1e-3; runs.push_back({"reg_l2_1e-3", h, Init::Xavier, true, 1.0}); }
        { Hyperparameters h = base(); h.input_noise = 0.3; h.flip_width = side; runs.push_back({"augment_noise_flip", h, Init::Xavier, true, 1.0}); }
        { Hyperparameters h = base(); h.l2 = 0; h.epochs = epochs * 2; runs.push_back({"overfit_10pct_no_reg", h, Init::Xavier, true, 0.10}); }
        { Hyperparameters h = base(); h.l2 = 3e-3; h.input_noise = 0.3; h.flip_width = side; h.epochs = epochs * 2;
          runs.push_back({"overfit_10pct_l2_aug", h, Init::Xavier, true, 0.10}); }

        std::ofstream csv(out / "mlp_runs.csv");
        csv << "run,epoch,train_loss,val_loss,train_accuracy,val_accuracy,weight_norm,gradient_norm\n";
        summary << ",\"mlp\":{\"features\":\"" << side << "x" << side << " grayscale pixels\",\"architecture\":[" << side * side
                << ",64,6],\"hidden_activation\":\"tanh\",\"runs\":{";
        bool first = true;
        for (const auto& r : runs) {
            Matrix x = r.normalize ? ztr : xtr, xv = r.normalize ? zva : xva, xt = r.normalize ? zte : test;
            std::vector<int> y = ytr;
            if (r.train_fraction < 1.0) {
                Matrix xs; std::vector<int> ys;
                for (size_t i = 0; i < x.size(); ++i) if (i % static_cast<size_t>(1.0 / r.train_fraction) == 0) { xs.push_back(x[i]); ys.push_back(y[i]); }
                x = xs; y = ys;
            }
            Network net({static_cast<size_t>(side * side), 64, 6}, Activation::Tanh, r.init, 42);
            const auto t0 = std::chrono::steady_clock::now();
            const auto hist = net.fit(x, y, xv, yva, r.hp, [&](const EpochRecord& e) {
                csv << r.name << "," << e.epoch << "," << e.train_loss << "," << e.val_loss << "," << e.train_accuracy << "," << e.val_accuracy
                    << "," << e.weight_norm << "," << e.gradient_norm << "\n";
            });
            const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            const double test_acc = net.accuracy(xt, ytest);
            summary << (first ? "" : ",") << "\"" << r.name << "\":{\"hyperparameters\":" << r.hp.to_json() << ",\"init\":\"" << name(r.init)
                    << "\",\"normalized\":" << (r.normalize ? "true" : "false") << ",\"train_samples\":" << x.size()
                    << ",\"parameters\":" << net.parameter_count() << ",\"final_train_accuracy\":" << hist.back().train_accuracy
                    << ",\"final_val_accuracy\":" << hist.back().val_accuracy << ",\"final_train_loss\":" << hist.back().train_loss
                    << ",\"final_val_loss\":" << hist.back().val_loss << ",\"test_accuracy\":" << test_acc << ",\"seconds\":" << secs << "}";
            first = false;
            std::cout << "[mlp] " << r.name << ": train " << hist.back().train_accuracy << " val " << hist.back().val_accuracy << " test " << test_acc
                      << " (" << secs << " s)\n";
        }
        Network probe({static_cast<size_t>(side * side), 16, 6}, Activation::Tanh, Init::Xavier, 1);
        Matrix gx(ztr.begin(), ztr.begin() + 8);
        std::vector<int> gy(ytr.begin(), ytr.begin() + 8);
        summary << "},\"gradient_check_max_relative_error\":" << probe.gradient_check(gx, gy) << "}";
    }

    // ---------------------------------------------------------------- learning rules
    {
        const Matrix data = correlated_gaussian(500, 0.5, 2.0, 0.5, 21);
        const HebbTrace hebb = run_hebbian(data, 0.0005, 15, false, 3);
        const HebbTrace oja = run_hebbian(data, 0.005, 15, true, 3);
        std::ofstream f(out / "hebbian.csv");
        f << "epoch,hebb_weight_norm,hebb_angle_deg,oja_weight_norm,oja_angle_deg\n";
        for (size_t e = 0; e < hebb.weight_norm.size(); ++e)
            f << e + 1 << "," << hebb.weight_norm[e] << "," << hebb.angle_to_pc_deg[e] << "," << oja.weight_norm[e] << "," << oja.angle_to_pc_deg[e] << "\n";
        cv::RNG rng(5);
        const Matrix centres = {{0, 0}, {5, 5}, {-5, 4}};
        Matrix pts;
        for (int i = 0; i < 300; ++i) pts.push_back({centres[i % 3][0] + rng.gaussian(0.6), centres[i % 3][1] + rng.gaussian(0.6)});
        const auto comp = run_competitive(pts, 3, 0.05, 20, 4);
        std::ofstream c(out / "competitive.csv");
        c << "epoch,quantization_error\n";
        for (size_t e = 0; e < comp.quantization_error.size(); ++e) c << e + 1 << "," << comp.quantization_error[e] << "\n";
        cv::Mat scatter(320, 320, CV_8UC3, cv::Scalar(30, 22, 14));
        auto P = [](const Vec& p) { return cv::Point(static_cast<int>(160 + p[0] * 22), static_cast<int>(200 - p[1] * 22)); };
        for (const auto& p : pts) cv::circle(scatter, P(p), 2, cv::Scalar(160, 140, 110), cv::FILLED);
        for (const auto& p : comp.prototypes) cv::drawMarker(scatter, P(p), cv::Scalar(197, 211, 34), cv::MARKER_CROSS, 18, 3);
        cv::imwrite((out / "competitive_prototypes.png").string(), titled(scatter, "competitive learning prototypes (+)"));
        Matrix px;
        std::vector<int> pt;
        for (int i = 0; i < 200; ++i) {
            const double a = rng.uniform(-1.0, 1.0), b = rng.uniform(-1.0, 1.0);
            px.push_back({a, b});
            pt.push_back(a + 2 * b > 0.3 ? 1 : 0);
        }
        const auto per = run_perceptron(px, pt, 0.1, 100);
        std::ofstream p(out / "perceptron.csv");
        p << "epoch,errors\n";
        for (size_t e = 0; e < per.errors_per_epoch.size(); ++e) p << e + 1 << "," << per.errors_per_epoch[e] << "\n";
        const Matrix bars = bar_patterns(4);
        RBM rbm(16, 8, 3);
        std::ofstream rb(out / "rbm.csv");
        rb << "epoch,reconstruction_error,mean_free_energy_train\n";
        for (int e = 1; e <= 300; ++e) {
            const double err = rbm.train_cd1(bars, 0.1, 7);
            double fe = 0;
            for (const auto& v : bars) fe += rbm.free_energy(v) / bars.size();
            rb << e << "," << err << "," << fe << "\n";
        }
        std::vector<cv::Mat> filt;
        for (const auto& w : rbm.w) {
            Matrix m(4, Vec(4));
            for (int i = 0; i < 16; ++i) m[i / 4][i % 4] = w[i];
            filt.push_back(to_image(m, true, 16));
        }
        cv::imwrite((out / "rbm_hidden_filters.png").string(), titled(hrow(filt), "RBM hidden-unit weights (4x4 bars, CD-1)"));
        summary << ",\"learning_rules\":{\"hebbian_final_norm\":" << hebb.weight_norm.back() << ",\"oja_final_norm\":" << oja.weight_norm.back()
                << ",\"oja_angle_to_pc_deg\":" << oja.angle_to_pc_deg.back() << ",\"competitive_final_quantization_error\":"
                << comp.quantization_error.back() << ",\"perceptron_epochs_to_converge\":" << per.errors_per_epoch.size()
                << ",\"perceptron_final_errors\":" << per.errors_per_epoch.back() << "}";
        std::cout << "[rules] Oja angle " << oja.angle_to_pc_deg.back() << " deg, perceptron epochs " << per.errors_per_epoch.size() << "\n";
    }
    summary << "}";
    std::ofstream(out / "fundamentals_summary.json") << summary.str();
    std::cout << "Wrote " << out << "\n";
    return 0;
}
