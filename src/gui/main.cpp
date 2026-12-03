// Industrial Surface Defect Inspection Platform - Qt6 desktop application entry point.
//   idi_gui [--config path/to/app_config.yaml] [--image path/to/image.jpg] [--inspect]
//   idi_gui --capture <dir> --batch <image folder> [--focus <image>]
//       Documentation mode: inspects every image in the folder through the real pipeline, then saves a
//       screenshot of every page into <dir> and exits. Used to produce the presentation screenshots.
#include "idi/config.hpp"
#include "main_window.hpp"

#include <QApplication>
#include <QCommandLineParser>
#include <QDir>
#include <QDirIterator>
#include <QMessageBox>
#include <QTimer>

static int capture(MainWindow& w, const QString& outDir, const QString& batchDir, const QString& focus) {
    QDir().mkpath(outDir);
    QStringList files;
    QDirIterator it(batchDir, {"*.jpg", "*.jpeg", "*.png", "*.bmp"}, QDir::Files);
    while (it.hasNext()) files << it.next();
    files.sort();
    int inspected = 0;
    for (const QString& f : files)
        if (w.loadImage(f) && w.runInspectionBlocking()) ++inspected;
    auto shot = [&](int page, const QString& name) {
        w.showPage(page);
        for (int i = 0; i < 5; ++i) QApplication::processEvents();
        return w.grab().save(outDir + "/" + name + ".png");
    };
    // Last batch image is shown on the inspection/results pages; optionally re-inspect a chosen image too.
    bool ok = shot(1, "inspection_last") && shot(2, "results_last");
    if (!focus.isEmpty() && w.loadImage(focus) && w.runInspectionBlocking()) {
        ok = ok && shot(1, "inspection_focus") && shot(2, "results_focus");
        // Reports produced by the application's own export code (the same paths as the Export Report menu).
        ok = ok && w.exportReport(outDir + "/inspection_report.pdf") && w.exportReport(outDir + "/inspection_report.json") &&
             w.exportReport(outDir + "/inspection_report.csv") && w.saveAnnotated(outDir + "/annotated_result.png");
    }
    ok = ok && shot(0, "dashboard") && shot(3, "model_info") && shot(4, "evaluation") && shot(5, "history") && shot(6, "settings");
    qInfo("capture: %d of %d images inspected, screenshots in %s", inspected, static_cast<int>(files.size()), qPrintable(outDir));
    return ok ? 0 : 1;
}

int main(int argc, char** argv) {
    QApplication app(argc, argv);
    QApplication::setApplicationName("Industrial Defect Inspection");
    QApplication::setApplicationVersion("1.0.0");
    QApplication::setStyle("Fusion");

    QCommandLineParser parser;
    parser.setApplicationDescription("Industrial Surface Defect Inspection Platform (C++ / Qt / ONNX Runtime)");
    parser.addHelpOption();
    parser.addVersionOption();
    QCommandLineOption configOpt("config", "Path to app_config.yaml.", "path");
    QCommandLineOption imageOpt("image", "Image to open at start-up.", "path");
    QCommandLineOption inspectOpt("inspect", "Run the inspection on --image immediately.");
    QCommandLineOption captureOpt("capture", "Documentation mode: save page screenshots to this folder and exit.", "dir");
    QCommandLineOption batchOpt("batch", "Folder of images to inspect before capturing.", "dir");
    QCommandLineOption focusOpt("focus", "Image to inspect last and capture separately.", "path");
    QCommandLineOption sizeOpt("size", "Window size WxH for capture (default 1600x900).", "WxH", "1600x900");
    parser.addOptions({configOpt, imageOpt, inspectOpt, captureOpt, batchOpt, focusOpt, sizeOpt});
    parser.process(app);

    QString config = parser.value(configOpt);
    if (config.isEmpty())
        config = QString::fromStdString(idi::find_default_config({QDir::currentPath().toStdString(),
                                                                  QCoreApplication::applicationDirPath().toStdString()}));
    if (config.isEmpty()) {
        QMessageBox::critical(nullptr, "Configuration not found",
                              "Could not find configs/app_config.yaml next to or above the executable or the working "
                              "directory. Start with --config <path>.");
        return 2;
    }
    MainWindow w(QDir(config).absolutePath());
    if (parser.isSet(captureOpt)) {
        const QStringList wh = parser.value(sizeOpt).split('x');
        w.resize(wh.value(0, "1600").toInt(), wh.value(1, "900").toInt());
        w.show();
        QApplication::processEvents();
        return capture(w, parser.value(captureOpt), parser.value(batchOpt), parser.value(focusOpt));
    }
    w.show();
    if (parser.isSet(imageOpt) && w.loadImage(parser.value(imageOpt))) {
        w.showPage(1);
        if (parser.isSet(inspectOpt)) QTimer::singleShot(200, &w, [&w] { w.runInspectionBlocking(); });
    }
    return app.exec();
}
