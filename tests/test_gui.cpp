// GUI acceptance test (runs headless with QT_QPA_PLATFORM=offscreen):
// window launches, models load, an image is inspected through the real C++ pipeline, the results
// table is populated, and Save / JSON / CSV / PDF exports produce valid files.
#include "main_window.hpp"
#include "test_framework.hpp"

#include <QApplication>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QImage>
#include <QJsonDocument>
#include <QJsonObject>
#include <QTemporaryDir>

#include <opencv2/imgcodecs.hpp>

static int g_argc = 1;
static char g_name[] = "test_gui";
static char* g_argv[] = {g_name, nullptr};

TEST_CASE("main window inspects an image end to end and exports reports") {
    QApplication app(g_argc, g_argv);
    // Use a temporary copy of the configuration so history/annotated output goes to a temp dir.
    QTemporaryDir tmp;
    CHECK(tmp.isValid());
    const QString src = QString(IDI_SOURCE_DIR) + "/configs/app_config.yaml";
    idi::AppConfig cfg = idi::AppConfig::load(src.toStdString());
    cfg.output_dir = tmp.filePath("out").toStdString();
    const QString cfgPath = QString(IDI_SOURCE_DIR) + "/configs/.test_gui_config.yaml";
    cfg.save(cfgPath.toStdString());

    {
        MainWindow w(cfgPath);
        w.show();
        app.processEvents();
        CHECK(w.modelsReady());
        if (!w.modelsReady()) std::cerr << "  model error: " << w.modelError().toStdString() << "\n";

        CHECK(!w.loadImage(tmp.filePath("missing.png")));   // invalid input handled gracefully
        const QString img = QString(IDI_SOURCE_DIR) + "/datasets/NEU-DET/validation/images/scratches/scratches_241.jpg";
        CHECK(w.loadImage(img));
        CHECK(w.runInspectionBlocking());
        const auto* r = w.lastResult();
        CHECK(r != nullptr);
        if (r) {
            CHECK(r->ok());
            CHECK(w.resultRowCount() == static_cast<int>(r->detections.size()));
            CHECK(w.verdictText() == QString(idi::to_string(r->verdict)));
        }
        CHECK(w.historyRowCount() == 1);
        for (int page = 0; page < 7; ++page) { w.showPage(page); app.processEvents(); }

        const QString png = tmp.filePath("saved.png");
        CHECK(w.saveAnnotated(png));
        CHECK(!QImage(png).isNull());
        CHECK(!w.saveAnnotated(tmp.filePath("bad.unknown_ext")));

        const QString json = tmp.filePath("report.json");
        CHECK(w.exportReport(json));
        QFile jf(json);
        CHECK(jf.open(QIODevice::ReadOnly));
        const QJsonObject o = QJsonDocument::fromJson(jf.readAll()).object();
        CHECK(o["image"].toString() == img);
        if (r) CHECK(o["detections"].toArray().size() == static_cast<int>(r->detections.size()));

        CHECK(w.exportReport(tmp.filePath("report.csv")));
        CHECK(QFileInfo(tmp.filePath("report.csv")).size() > 100);
        CHECK(w.exportReport(tmp.filePath("report.pdf")));
        QFile pf(tmp.filePath("report.pdf"));
        CHECK(pf.open(QIODevice::ReadOnly) && pf.read(5) == "%PDF-");
        CHECK(w.exportHistory(tmp.filePath("history.csv")));
        CHECK(w.exportHistory(tmp.filePath("history.json")));
        CHECK(QFileInfo(tmp.filePath("history.json")).size() > 50);

        // Grab a screenshot of each main page for the documentation.
        const QString shots = QString(IDI_SOURCE_DIR) + "/docs/screenshots";
        QDir().mkpath(shots);
        w.resize(1440, 900);
        const char* names[] = {"01_dashboard", "02_inspection", "03_results", "04_model_info", "05_evaluation", "06_history", "07_settings"};
        for (int page = 0; page < 7; ++page) {
            w.showPage(page);
            app.processEvents();
            w.grab().save(shots + "/" + names[page] + ".png");
        }
    }
    QFile::remove(cfgPath);
}

TEST_MAIN()
