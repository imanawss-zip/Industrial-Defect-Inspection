#include "main_window.hpp"

#include "idi/onnx_model.hpp"
#include "idi/report.hpp"
#include "widgets.hpp"

#include <QApplication>
#include <QCheckBox>
#include <QComboBox>
#include <QDateTime>
#include <QDesktopServices>
#include <QDir>
#include <QDirIterator>
#include <QDoubleSpinBox>
#include <QFile>
#include <QFileDialog>
#include <QFileInfo>
#include <QFormLayout>
#include <QGridLayout>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QJsonDocument>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QMenu>
#include <QMessageBox>
#include <QPageSize>
#include <QPdfWriter>
#include <QProgressBar>
#include <QPushButton>
#include <QScrollArea>
#include <QSpinBox>
#include <QStandardItemModel>
#include <QStyle>
#include <QSplitter>
#include <QStackedWidget>
#include <QStatusBar>
#include <QTableWidget>
#include <QTextBrowser>
#include <QTextDocument>
#include <QTextStream>
#include <QUrl>
#include <QVBoxLayout>
#include <QtConcurrent/QtConcurrentRun>

#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <map>

namespace {

QString pct(double v, int prec = 1) { return QString::number(100.0 * v, 'f', prec) + "%"; }

QTableWidget* makeTable(const QStringList& headers) {
    auto* t = new QTableWidget(0, headers.size());
    t->setHorizontalHeaderLabels(headers);
    t->horizontalHeader()->setSectionResizeMode(QHeaderView::Stretch);
    t->horizontalHeader()->setHighlightSections(false);
    t->verticalHeader()->setVisible(false);
    t->setEditTriggers(QAbstractItemView::NoEditTriggers);
    t->setSelectionBehavior(QAbstractItemView::SelectRows);
    t->setAlternatingRowColors(true);
    t->setShowGrid(false);
    return t;
}

QTableWidgetItem* cell(const QString& text, const QString& color = {}) {
    auto* i = new QTableWidgetItem(text);
    if (!color.isEmpty()) i->setForeground(QColor(color));
    return i;
}

QString verdictColor(const QString& v) {
    if (v == "PASS") return theme::kPass;
    if (v == "REVIEW") return theme::kReview;
    if (v == "FAIL" || v == "ERROR") return theme::kFail;
    return "#e6f1f7";
}

QFrame* panel() {
    auto* f = new QFrame;
    f->setObjectName("panel");
    return f;
}

QLabel* label(const QString& text, const char* object = nullptr) {
    auto* l = new QLabel(text);
    if (object) l->setObjectName(object);
    return l;
}

QJsonObject readJson(const QString& path) {
    QFile f(path);
    if (!f.open(QIODevice::ReadOnly)) return {};
    return QJsonDocument::fromJson(f.readAll()).object();
}

}  // namespace

// =====================================================================================
MainWindow::MainWindow(const QString& configPath, QWidget* parent) : QMainWindow(parent), configPath_(configPath) {
    setWindowTitle("Industrial Surface Defect Inspection Platform");
    resize(1440, 900);
    setMinimumSize(1024, 680);
    try {
        config_ = idi::AppConfig::load(configPath.toStdString());
    } catch (const std::exception& e) {
        modelError_ = QString::fromStdString(e.what());
    }

    auto* root = new QWidget;
    root->setObjectName("root");
    auto* rootLayout = new QHBoxLayout(root);
    rootLayout->setContentsMargins(0, 0, 0, 0);
    rootLayout->setSpacing(0);

    auto* sidebar = new QFrame;
    sidebar->setObjectName("sidebar");
    sidebar->setFixedWidth(230);
    auto* sl = new QVBoxLayout(sidebar);
    sl->setContentsMargins(10, 18, 10, 12);
    sl->addWidget(label("◆ DefectScope", "brand"));
    sl->addWidget(label("SURFACE INSPECTION SUITE", "brandSub"));
    nav_ = new QListWidget;
    nav_->setObjectName("nav");
    for (const char* name : {"Dashboard", "Image Inspection", "Inspection Results", "Model Information", "Evaluation",
                             "Inspection History", "Settings"})
        nav_->addItem(name);
    sl->addWidget(nav_, 1);
    auto* foot = label("C++17 · Qt 6 · ONNX Runtime · OpenCV\nPrototype — not safety certified", "muted");
    foot->setWordWrap(true);
    foot->setStyleSheet("font-size:11px; padding:6px;");
    sl->addWidget(foot);
    rootLayout->addWidget(sidebar);

    stack_ = new QStackedWidget;
    stack_->addWidget(buildDashboard());
    stack_->addWidget(buildInspection());
    stack_->addWidget(buildResults());
    stack_->addWidget(buildModelInfo());
    stack_->addWidget(buildEvaluation());
    stack_->addWidget(buildHistory());
    stack_->addWidget(buildSettings());
    rootLayout->addWidget(stack_, 1);
    setCentralWidget(root);
    connect(nav_, &QListWidget::currentRowChanged, this, [this](int row) {
        stack_->setCurrentIndex(row);
        if (row == Evaluation) refreshEvaluation();
        if (row == ModelInfo) refreshModelInfo();
    });

    progress_ = new QProgressBar;
    progress_->setFixedWidth(220);
    progress_->setVisible(false);
    cancelButton_ = new QPushButton("Cancel batch");
    cancelButton_->setVisible(false);
    connect(cancelButton_, &QPushButton::clicked, this, [this] { cancelBatch_ = true; });
    statusBar()->addPermanentWidget(progress_);
    statusBar()->addPermanentWidget(cancelButton_);

    connect(&watcher_, &QFutureWatcher<InspectionJob>::finished, this, [this] {
        finishJob(watcher_.result(), true);
        setBusy(false);
    });

    setStyleSheet(theme::styleSheet());
    if (modelError_.isEmpty()) {
        loadSettingsFromConfig();
        reloadModels();
    } else {
        statusBar()->showMessage("Configuration error: " + modelError_);
    }
    loadHistory();
    refreshDashboard();
    nav_->setCurrentRow(Dashboard);
}

MainWindow::~MainWindow() {
    cancelBatch_ = true;
    if (batchFuture_.isRunning()) batchFuture_.waitForFinished();
    if (watcher_.isRunning()) watcher_.waitForFinished();
}

void MainWindow::showPage(int index) { nav_->setCurrentRow(index); }

QWidget* MainWindow::pageShell(const QString& title, const QString& subtitle, QVBoxLayout** body) {
    auto* page = new QWidget;
    page->setObjectName("page");
    auto* l = new QVBoxLayout(page);
    l->setContentsMargins(26, 20, 26, 18);
    l->setSpacing(14);
    auto* head = new QHBoxLayout;
    auto* titles = new QVBoxLayout;
    titles->setSpacing(2);
    titles->addWidget(label(title, "pageTitle"));
    titles->addWidget(label(subtitle, "pageSubtitle"));
    head->addLayout(titles, 1);
    if (!headerStatus_) {
        headerStatus_ = label("Models not loaded", "statusPillBad");
        head->addWidget(headerStatus_, 0, Qt::AlignTop);
    }
    l->addLayout(head);
    *body = l;
    return page;
}

// ------------------------------------------------------------------------------ pages
QWidget* MainWindow::buildDashboard() {
    QVBoxLayout* l;
    QWidget* page = pageShell("Quality Control Dashboard", "Live statistics from the local inspection history (no simulated values)", &l);
    auto* kpis = new QGridLayout;
    kpis->setSpacing(12);
    kTotal_ = new KpiCard("Total inspected");
    kDefects_ = new KpiCard("Defects detected");
    kTop_ = new KpiCard("Top confidence (last)");
    kModel_ = new KpiCard("Model status");
    kTime_ = new KpiCard("Processing time (last)");
    kVerdicts_ = new KpiCard("Pass / Review / Fail");
    KpiCard* cards[] = {kTotal_, kDefects_, kTop_, kModel_, kTime_, kVerdicts_};
    for (int i = 0; i < 6; ++i) kpis->addWidget(cards[i], 0, i);
    l->addLayout(kpis);

    auto* row = new QHBoxLayout;
    row->setSpacing(14);
    auto* chartPanel = panel();
    auto* cl = new QVBoxLayout(chartPanel);
    cl->addWidget(label("DETECTIONS BY DEFECT CLASS", "sectionTitle"));
    classChart_ = new BarChart;
    cl->addWidget(classChart_, 1);
    row->addWidget(chartPanel, 3);
    auto* thumbPanel = panel();
    auto* tl = new QVBoxLayout(thumbPanel);
    tl->addWidget(label("LATEST ANNOTATED RESULT", "sectionTitle"));
    lastThumb_ = new ImageView("No inspection yet");
    tl->addWidget(lastThumb_, 1);
    row->addWidget(thumbPanel, 2);
    l->addLayout(row, 3);

    auto* recentPanel = panel();
    auto* rl = new QVBoxLayout(recentPanel);
    auto* rh = new QHBoxLayout;
    rh->addWidget(label("RECENT INSPECTIONS", "sectionTitle"), 1);
    auto* go = new QPushButton("Inspect an image →");
    go->setObjectName("primary");
    connect(go, &QPushButton::clicked, this, [this] { showPage(Inspection); });
    rh->addWidget(go);
    rl->addLayout(rh);
    recentTable_ = makeTable({"Timestamp", "Image", "Verdict", "Detections", "Top defect", "Confidence", "Time (ms)"});
    rl->addWidget(recentTable_, 1);
    l->addWidget(recentPanel, 2);
    return page;
}

QWidget* MainWindow::buildInspection() {
    QVBoxLayout* l;
    QWidget* page = pageShell("Image Inspection", "Select a steel surface image and run the C++ ONNX Runtime pipeline", &l);
    auto* bar = new QHBoxLayout;
    bar->setSpacing(8);
    selectButton_ = new QPushButton("Select Image…");
    folderButton_ = new QPushButton("Inspect Folder…");
    runButton_ = new QPushButton("▶  Run Inspection");
    runButton_->setObjectName("primary");
    saveButton_ = new QPushButton("Save Annotated…");
    exportButton_ = new QPushButton("Export Report ▾");
    auto* menu = new QMenu(exportButton_);
    menu->addAction("JSON report…", this, [this] {
        const QString p = QFileDialog::getSaveFileName(this, "Export JSON report", outputDir() + "/inspection_report.json", "JSON (*.json)");
        if (!p.isEmpty() && !exportReport(p)) QMessageBox::critical(this, "Export failed", "Could not write " + p);
    });
    menu->addAction("CSV report…", this, [this] {
        const QString p = QFileDialog::getSaveFileName(this, "Export CSV report", outputDir() + "/inspection_report.csv", "CSV (*.csv)");
        if (!p.isEmpty() && !exportReport(p)) QMessageBox::critical(this, "Export failed", "Could not write " + p);
    });
    menu->addAction("PDF report…", this, [this] {
        const QString p = QFileDialog::getSaveFileName(this, "Export PDF report", outputDir() + "/inspection_report.pdf", "PDF (*.pdf)");
        if (!p.isEmpty() && !exportReport(p)) QMessageBox::critical(this, "Export failed", "Could not write " + p);
    });
    exportButton_->setMenu(menu);
    showBoxes_ = new QCheckBox("Boxes");
    showLabels_ = new QCheckBox("Labels");
    showSeg_ = new QCheckBox("Segmentation overlay");
    for (auto* c : {showBoxes_, showLabels_, showSeg_}) {
        c->setChecked(true);
        connect(c, &QCheckBox::toggled, this, [this] { rerender(); });
    }
    for (auto* w : std::initializer_list<QWidget*>{selectButton_, folderButton_, runButton_}) bar->addWidget(w);
    bar->addSpacing(14);
    for (auto* w : {showBoxes_, showLabels_, showSeg_}) bar->addWidget(w);
    bar->addStretch();
    bar->addWidget(saveButton_);
    bar->addWidget(exportButton_);
    l->addLayout(bar);
    saveButton_->setEnabled(false);
    exportButton_->setEnabled(false);

    connect(selectButton_, &QPushButton::clicked, this, [this] {
        const QString start = QString::fromStdString(config_.resolve(config_.input_dir));
        const QString p = QFileDialog::getOpenFileName(this, "Select steel surface image", start,
                                                       "Images (*.jpg *.jpeg *.png *.bmp *.tif *.tiff)");
        if (!p.isEmpty() && !loadImage(p)) QMessageBox::warning(this, "Invalid image", "The file could not be decoded as an image:\n" + p);
    });
    connect(runButton_, &QPushButton::clicked, this, [this] { startInspection(); });
    connect(folderButton_, &QPushButton::clicked, this, [this] { startFolderInspection(); });
    connect(saveButton_, &QPushButton::clicked, this, [this] {
        const QString p = QFileDialog::getSaveFileName(this, "Save annotated image", outputDir() + "/annotated_result.png",
                                                       "PNG (*.png);;JPEG (*.jpg)");
        if (p.isEmpty()) return;
        if (saveAnnotated(p)) statusBar()->showMessage("Saved " + p, 6000);
        else QMessageBox::critical(this, "Save failed", "Could not write " + p);
    });

    auto* split = new QSplitter(Qt::Horizontal);
    auto* views = new QWidget;
    auto* vl = new QHBoxLayout(views);
    vl->setContentsMargins(0, 0, 0, 0);
    vl->setSpacing(12);
    auto* origPanel = panel();
    auto* ol = new QVBoxLayout(origPanel);
    ol->addWidget(label("ORIGINAL", "sectionTitle"));
    originalView_ = new ImageView("Select an image to begin");
    ol->addWidget(originalView_, 1);
    imageInfo_ = label("No image loaded", "muted");
    imageInfo_->setWordWrap(true);
    ol->addWidget(imageInfo_);
    auto* annPanel = panel();
    auto* al = new QVBoxLayout(annPanel);
    al->addWidget(label("ANNOTATED RESULT", "sectionTitle"));
    annotatedView_ = new ImageView("Run inspection to see detections");
    al->addWidget(annotatedView_, 1);
    vl->addWidget(origPanel, 1);
    vl->addWidget(annPanel, 1);
    split->addWidget(views);

    auto* side = panel();
    side->setMinimumWidth(300);
    side->setMaximumWidth(400);
    auto* sl = new QVBoxLayout(side);
    sl->addWidget(label("DECISION", "sectionTitle"));
    verdictLabel_ = label("—", "verdict");
    verdictLabel_->setAlignment(Qt::AlignCenter);
    verdictLabel_->setStyleSheet("background:#16263a; color:#7f9cb2;");
    sl->addWidget(verdictLabel_);
    verdictReason_ = label("", "muted");
    verdictReason_->setWordWrap(true);
    sl->addWidget(verdictReason_);
    auto* disc = label("Prototype policy (configurable in Settings). Not an industrial safety certification — "
                       "final disposition requires a qualified inspector.", "disclaimer");
    disc->setWordWrap(true);
    sl->addWidget(disc);
    sl->addSpacing(6);
    sl->addWidget(label("DEFECT TYPE (CLASSIFIER)", "sectionTitle"));
    classLabel_ = label("—");
    classLabel_->setStyleSheet("font-size:16px; font-weight:700;");
    sl->addWidget(classLabel_);
    probChart_ = new BarChart;
    probChart_->setMinimumHeight(190);
    sl->addWidget(probChart_);
    sl->addWidget(label("SEGMENTATION", "sectionTitle"));
    segLabel_ = label("—", "muted");
    segLabel_->setWordWrap(true);
    sl->addWidget(segLabel_);
    sl->addWidget(label("TIMING", "sectionTitle"));
    timingLabel_ = label("—", "muted");
    timingLabel_->setWordWrap(true);
    sl->addWidget(timingLabel_);
    sl->addStretch();
    split->addWidget(side);
    split->setStretchFactor(0, 4);
    split->setStretchFactor(1, 1);
    l->addWidget(split, 1);
    return page;
}

QWidget* MainWindow::buildResults() {
    QVBoxLayout* l;
    QWidget* page = pageShell("Inspection Results", "Per-detection output of the most recent inspection", &l);
    resultsHeader_ = label("No inspection has been run yet.", "muted");
    l->addWidget(resultsHeader_);
    auto* p1 = panel();
    auto* l1 = new QVBoxLayout(p1);
    l1->addWidget(label("DETECTED DEFECT INSTANCES (YOLO)", "sectionTitle"));
    detTable_ = makeTable({"Detection ID", "Defect category", "Confidence", "X", "Y", "Width", "Height", "Timestamp", "Status"});
    l1->addWidget(detTable_);
    l->addWidget(p1, 3);
    auto* p2 = panel();
    auto* l2 = new QVBoxLayout(p2);
    l2->addWidget(label("SEGMENTED DEFECT REGIONS (U-NET, CONNECTED COMPONENTS)", "sectionTitle"));
    regionTable_ = makeTable({"Region ID", "X", "Y", "Width", "Height", "Area (px)", "Area share"});
    l2->addWidget(regionTable_);
    l->addWidget(p2, 2);
    return page;
}

QWidget* MainWindow::buildModelInfo() {
    QVBoxLayout* l;
    QWidget* page = pageShell("Model Information", "Loaded ONNX models, read from the live ONNX Runtime sessions", &l);
    auto* scroll = new QScrollArea;
    scroll->setWidgetResizable(true);
    scroll->setFrameShape(QFrame::NoFrame);
    modelInfoHost_ = new QWidget;
    new QVBoxLayout(modelInfoHost_);
    scroll->setWidget(modelInfoHost_);
    l->addWidget(scroll, 1);
    return page;
}

QWidget* MainWindow::buildEvaluation() {
    QVBoxLayout* l;
    QWidget* page = pageShell("Evaluation Dashboard", "Measured results loaded from evaluation/ (generated by the evaluation scripts)", &l);
    evalSource_ = label("", "muted");
    evalSource_->setWordWrap(true);
    l->addWidget(evalSource_);
    auto* split = new QSplitter(Qt::Horizontal);
    evalNotes_ = new QTextBrowser;
    evalNotes_->setOpenExternalLinks(false);
    split->addWidget(evalNotes_);
    auto* fp = panel();
    auto* fl = new QVBoxLayout(fp);
    auto* fh = new QHBoxLayout;
    fh->addWidget(label("FIGURE", "sectionTitle"));
    figureCombo_ = new QComboBox;
    fh->addWidget(figureCombo_, 1);
    fl->addLayout(fh);
    figureView_ = new ImageView("No figures found in evaluation/figures");
    fl->addWidget(figureView_, 1);
    split->addWidget(fp);
    split->setStretchFactor(0, 1);
    split->setStretchFactor(1, 1);
    l->addWidget(split, 1);
    connect(figureCombo_, &QComboBox::currentIndexChanged, this, [this](int) {
        const QString p = figureCombo_->currentData().toString();
        QImage img(p);
        if (img.isNull()) figureView_->clearImage(); else figureView_->setImage(img);
    });
    return page;
}

QWidget* MainWindow::buildHistory() {
    QVBoxLayout* l;
    QWidget* page = pageShell("Inspection History", "Every inspection is stored locally in <output>/history.jsonl", &l);
    auto* bar = new QHBoxLayout;
    historyFilter_ = new QComboBox;
    historyFilter_->addItems({"All verdicts", "PASS", "REVIEW", "FAIL", "ERROR"});
    auto* open = new QPushButton("Open selected");
    auto* csv = new QPushButton("Export CSV…");
    auto* json = new QPushButton("Export JSON…");
    auto* refresh = new QPushButton("Refresh");
    auto* clear = new QPushButton("Clear history");
    clear->setObjectName("danger");
    bar->addWidget(label("Filter:", "muted"));
    bar->addWidget(historyFilter_);
    bar->addStretch();
    for (auto* b : {open, refresh, csv, json, clear}) bar->addWidget(b);
    l->addLayout(bar);
    historyTable_ = makeTable({"Timestamp", "Image", "Verdict", "Detections", "Top defect", "Top conf.", "Classifier", "Defect area",
                               "Time (ms)"});
    l->addWidget(historyTable_, 1);
    connect(historyFilter_, &QComboBox::currentIndexChanged, this, [this](int) { loadHistory(); });
    connect(refresh, &QPushButton::clicked, this, [this] { loadHistory(); refreshDashboard(); });
    connect(csv, &QPushButton::clicked, this, [this] {
        const QString p = QFileDialog::getSaveFileName(this, "Export history CSV", outputDir() + "/inspection_history.csv", "CSV (*.csv)");
        if (!p.isEmpty() && !exportHistory(p)) QMessageBox::critical(this, "Export failed", "Could not write " + p);
        else if (!p.isEmpty()) statusBar()->showMessage("Exported " + p, 6000);
    });
    connect(json, &QPushButton::clicked, this, [this] {
        const QString p = QFileDialog::getSaveFileName(this, "Export history JSON", outputDir() + "/inspection_history.json", "JSON (*.json)");
        if (!p.isEmpty() && !exportHistory(p)) QMessageBox::critical(this, "Export failed", "Could not write " + p);
        else if (!p.isEmpty()) statusBar()->showMessage("Exported " + p, 6000);
    });
    connect(clear, &QPushButton::clicked, this, [this] {
        if (QMessageBox::question(this, "Clear history", "Delete all stored inspection records? Annotated images are kept.") !=
            QMessageBox::Yes)
            return;
        QFile::remove(historyPath());
        loadHistory();
        refreshDashboard();
    });
    auto openRecord = [this] {
        const int row = historyTable_->currentRow();
        if (row < 0) return;
        const QString img = historyTable_->item(row, 1)->data(Qt::UserRole).toString();
        if (!img.isEmpty() && loadImage(img)) showPage(Inspection);
        const QString ann = historyTable_->item(row, 0)->data(Qt::UserRole).toString();
        QImage a(ann);
        if (!a.isNull()) annotatedView_->setImage(a);
    };
    connect(open, &QPushButton::clicked, this, openRecord);
    connect(historyTable_, &QTableWidget::cellDoubleClicked, this, openRecord);
    return page;
}

QWidget* MainWindow::buildSettings() {
    QVBoxLayout* l;
    QWidget* page = pageShell("Settings", "Thresholds apply immediately; model and device changes reload the ONNX sessions", &l);
    auto* grid = new QHBoxLayout;
    grid->setSpacing(14);
    auto mkSpin = [](double lo, double hi, double step, int dec) {
        auto* s = new QDoubleSpinBox;
        s->setRange(lo, hi);
        s->setSingleStep(step);
        s->setDecimals(dec);
        return s;
    };
    auto* p1 = panel();
    auto* f1 = new QFormLayout(p1);
    f1->setLabelAlignment(Qt::AlignRight);
    f1->addRow(label("DETECTION & DECISION POLICY", "sectionTitle"));
    sConf_ = mkSpin(0.01, 0.99, 0.05, 2);
    sNms_ = mkSpin(0.05, 0.95, 0.05, 2);
    sReview_ = mkSpin(0.01, 0.99, 0.05, 2);
    sFail_ = mkSpin(0.01, 0.99, 0.05, 2);
    sArea_ = mkSpin(0.0, 100.0, 0.05, 3);
    sArea_->setSuffix(" %");
    sPixel_ = mkSpin(0.05, 0.95, 0.05, 2);
    sSource_ = new QComboBox;
    sSource_->addItem("Combined (detector + segmenter)", "combined");
    sSource_->addItem("Segmentation only", "segmentation");
    sSource_->addItem("Detection only", "detection");
    f1->addRow("Decision source", sSource_);
    f1->addRow("Confidence threshold", sConf_);
    f1->addRow("NMS IoU threshold", sNms_);
    f1->addRow("REVIEW at confidence ≥", sReview_);
    f1->addRow("FAIL at confidence ≥", sFail_);
    f1->addRow("FAIL at confident area ≥", sArea_);
    f1->addRow("Segmentation pixel threshold", sPixel_);
    sDecision_ = mkSpin(0.05, 0.99, 0.05, 2);
    f1->addRow("Reject decision pixel prob ≥", sDecision_);
    grid->addWidget(p1, 1);

    auto* p2 = panel();
    auto* f2 = new QFormLayout(p2);
    f2->setLabelAlignment(Qt::AlignRight);
    f2->addRow(label("MODELS & RUNTIME", "sectionTitle"));
    auto modelRow = [this](QComboBox*& combo, const QString& title) {
        combo = new QComboBox;
        combo->setEditable(true);
        combo->setMinimumWidth(320);
        auto* w = new QWidget;
        auto* h = new QHBoxLayout(w);
        h->setContentsMargins(0, 0, 0, 0);
        h->addWidget(combo, 1);
        auto* b = new QPushButton("Browse");
        b->setFixedWidth(84);
        h->addWidget(b);
        QComboBox* c = combo;
        connect(b, &QPushButton::clicked, this, [this, c, title] {
            const QString p = QFileDialog::getOpenFileName(this, title, QString::fromStdString(config_.resolve("models")), "ONNX (*.onnx)");
            if (!p.isEmpty()) c->setCurrentText(p);
        });
        return w;
    };
    f2->addRow("Detector (YOLO ONNX)", modelRow(sDetector_, "Select detector model"));
    sClsEnabled_ = new QCheckBox("Enable classifier");
    f2->addRow("", sClsEnabled_);
    f2->addRow("Classifier (ONNX)", modelRow(sClassifier_, "Select classifier model"));
    sSegEnabled_ = new QCheckBox("Enable segmentation");
    f2->addRow("", sSegEnabled_);
    f2->addRow("Segmenter (ONNX)", modelRow(sSegmenter_, "Select segmentation model"));
    sDevice_ = new QComboBox;
    sDevice_->addItem("CPU", "cpu");
    sDevice_->addItem("GPU (CUDA)", "cuda");
    if (!idi::cuda_available()) {
        auto* item = qobject_cast<QStandardItemModel*>(sDevice_->model());
        if (item) item->item(1)->setEnabled(false);
        sDevice_->setItemText(1, "GPU (CUDA) — not available in this ONNX Runtime build");
    }
    f2->addRow("Inference device", sDevice_);
    sThreads_ = new QSpinBox;
    sThreads_->setRange(1, 32);
    f2->addRow("CPU threads", sThreads_);
    auto dirRow = [this](QLineEdit*& edit) {
        edit = new QLineEdit;
        auto* w = new QWidget;
        auto* h = new QHBoxLayout(w);
        h->setContentsMargins(0, 0, 0, 0);
        h->addWidget(edit, 1);
        auto* b = new QPushButton("Browse");
        b->setFixedWidth(84);
        h->addWidget(b);
        QLineEdit* e = edit;
        connect(b, &QPushButton::clicked, this, [this, e] {
            const QString d = QFileDialog::getExistingDirectory(this, "Select directory", QString::fromStdString(config_.resolve(e->text().toStdString())));
            if (!d.isEmpty()) e->setText(d);
        });
        return w;
    };
    f2->addRow("Input image directory", dirRow(sInput_));
    f2->addRow("Output directory", dirRow(sOutput_));
    grid->addWidget(p2, 2);
    l->addLayout(grid);

    auto* buttons = new QHBoxLayout;
    auto* apply = new QPushButton("Apply");
    apply->setObjectName("primary");
    auto* save = new QPushButton("Apply && Save to config file");
    auto* revert = new QPushButton("Revert to config file");
    buttons->addWidget(apply);
    buttons->addWidget(save);
    buttons->addWidget(revert);
    buttons->addStretch();
    l->addLayout(buttons);
    auto* cfg = label("", "muted");
    cfg->setText("Configuration file: " + configPath_);
    cfg->setWordWrap(true);
    l->addWidget(cfg);
    l->addStretch();

    auto applyFn = [this](bool persist) {
        if (busy_) { QMessageBox::information(this, "Busy", "Wait for the running inspection to finish."); return; }
        bool reload = false;
        applySettingsToConfig(reload);
        if (reload) reloadModels();
        else if (pipeline_) pipeline_->mutable_config() = config_;
        if (persist) {
            try {
                config_.save(configPath_.toStdString());
                statusBar()->showMessage("Settings saved to " + configPath_, 6000);
            } catch (const std::exception& e) {
                QMessageBox::critical(this, "Save failed", e.what());
            }
        } else {
            statusBar()->showMessage(reload ? "Models reloaded with new settings" : "Thresholds applied", 5000);
        }
        if (last_ && pipeline_) {  // re-evaluate the decision of the displayed result with the new policy
            last_->result.verdict = pipeline_->decide(last_->result, last_->result.verdict_reason);
            rerender();
            updateResultTables();
        }
    };
    connect(apply, &QPushButton::clicked, this, [applyFn] { applyFn(false); });
    connect(save, &QPushButton::clicked, this, [applyFn] { applyFn(true); });
    connect(revert, &QPushButton::clicked, this, [this] {
        try {
            config_ = idi::AppConfig::load(configPath_.toStdString());
            loadSettingsFromConfig();
            reloadModels();
        } catch (const std::exception& e) {
            QMessageBox::critical(this, "Configuration error", e.what());
        }
    });
    return page;
}

// ------------------------------------------------------------------------------ settings/models
void MainWindow::loadSettingsFromConfig() {
    sConf_->setValue(config_.detector.confidence_threshold);
    sNms_->setValue(config_.detector.nms_threshold);
    sReview_->setValue(config_.policy.review_confidence);
    sFail_->setValue(config_.policy.fail_confidence);
    sArea_->setValue(100.0 * config_.policy.fail_area_fraction);
    sSource_->setCurrentIndex(std::max(0, static_cast<int>(sSource_->findData(QString::fromStdString(config_.policy.decision_source)))));
    sPixel_->setValue(config_.segmenter.pixel_threshold);
    sDecision_->setValue(config_.segmenter.decision_threshold);
    sClsEnabled_->setChecked(config_.classifier.enabled);
    sSegEnabled_->setChecked(config_.segmenter.enabled);
    sThreads_->setValue(config_.runtime.threads);
    sDevice_->setCurrentIndex(config_.runtime.device == "cuda" && idi::cuda_available() ? 1 : 0);
    sInput_->setText(QString::fromStdString(config_.input_dir));
    sOutput_->setText(QString::fromStdString(config_.output_dir));
    // Populate model choices by scanning models/ for exported ONNX graphs.
    const QString root = QString::fromStdString(config_.project_root);
    QStringList det, cls, seg;
    QDirIterator it(root + "/models", {"*.onnx"}, QDir::Files, QDirIterator::Subdirectories);
    while (it.hasNext()) {
        const QString abs = it.next();
        const QString rel = QDir(root).relativeFilePath(abs);
        const QString name = QFileInfo(abs).fileName();
        if (name.contains("detector") || rel.contains("detection")) det << rel;
        else if (name.contains("classifier") || rel.contains("classif")) cls << rel;
        else if (name.contains("segment")) seg << rel;
    }
    auto fill = [](QComboBox* c, QStringList items, const std::string& current) {
        items.sort();
        const QString cur = QString::fromStdString(current);
        if (!items.contains(cur)) items.prepend(cur);
        c->clear();
        c->addItems(items);
        c->setCurrentText(cur);
    };
    fill(sDetector_, det, config_.detector.model);
    fill(sClassifier_, cls, config_.classifier.model);
    fill(sSegmenter_, seg, config_.segmenter.model);
}

void MainWindow::applySettingsToConfig(bool& needsReload) {
    idi::AppConfig c = config_;
    c.detector.confidence_threshold = static_cast<float>(sConf_->value());
    c.detector.nms_threshold = static_cast<float>(sNms_->value());
    c.policy.review_confidence = static_cast<float>(sReview_->value());
    c.policy.fail_confidence = static_cast<float>(std::max(sFail_->value(), sReview_->value()));
    c.policy.fail_area_fraction = sArea_->value() / 100.0;
    c.policy.decision_source = sSource_->currentData().toString().toStdString();
    c.segmenter.pixel_threshold = static_cast<float>(sPixel_->value());
    c.segmenter.decision_threshold = static_cast<float>(sDecision_->value());
    c.classifier.enabled = sClsEnabled_->isChecked();
    c.segmenter.enabled = sSegEnabled_->isChecked();
    c.detector.model = sDetector_->currentText().toStdString();
    c.classifier.model = sClassifier_->currentText().toStdString();
    c.segmenter.model = sSegmenter_->currentText().toStdString();
    c.runtime.device = sDevice_->currentData().toString().toStdString();
    c.runtime.threads = sThreads_->value();
    c.input_dir = sInput_->text().toStdString();
    c.output_dir = sOutput_->text().toStdString();
    needsReload = !pipeline_ || c.detector.model != config_.detector.model || c.classifier.model != config_.classifier.model ||
                  c.segmenter.model != config_.segmenter.model || c.classifier.enabled != config_.classifier.enabled ||
                  c.segmenter.enabled != config_.segmenter.enabled || c.runtime.device != config_.runtime.device ||
                  c.runtime.threads != config_.runtime.threads;
    config_ = c;
}

void MainWindow::reloadModels() {
    QApplication::setOverrideCursor(Qt::WaitCursor);
    pipeline_.reset();
    try {
        pipeline_ = std::make_unique<idi::InspectionPipeline>(config_);
        modelError_.clear();
        const auto& m = pipeline_->detector().model();
        headerStatus_->setObjectName("statusPill");
        headerStatus_->setText("● Models ready · " + QString::fromStdString(m.provider()).remove("ExecutionProvider"));
        QString msg = "Models loaded";
        if (!m.fallback_reason().empty()) msg += " — " + QString::fromStdString(m.fallback_reason());
        statusBar()->showMessage(msg, 8000);
    } catch (const std::exception& e) {
        modelError_ = QString::fromStdString(e.what());
        headerStatus_->setObjectName("statusPillBad");
        headerStatus_->setText("● Model error");
        statusBar()->showMessage("Model loading failed: " + modelError_);
    }
    headerStatus_->style()->unpolish(headerStatus_);
    headerStatus_->style()->polish(headerStatus_);
    QApplication::restoreOverrideCursor();
    if (runButton_) runButton_->setEnabled(pipeline_ && !image_.empty());
    if (folderButton_) folderButton_->setEnabled(pipeline_ != nullptr);
    refreshModelInfo();
    refreshDashboard();
}

// ------------------------------------------------------------------------------ inspection
idi::RenderOptions MainWindow::renderOptions() const {
    idi::RenderOptions o;
    o.boxes = showBoxes_->isChecked();
    o.labels = showLabels_->isChecked();
    o.segmentation = showSeg_->isChecked();
    return o;
}

QString MainWindow::outputDir() const {
    const QString d = QString::fromStdString(config_.resolve(config_.output_dir.empty() ? "output" : config_.output_dir));
    QDir().mkpath(d);
    return d;
}

QString MainWindow::historyPath() const { return outputDir() + "/history.jsonl"; }

bool MainWindow::loadImage(const QString& path) {
    cv::Mat img = cv::imread(path.toStdString(), cv::IMREAD_COLOR);
    if (img.empty()) {
        statusBar()->showMessage("Cannot decode image: " + path, 8000);
        return false;
    }
    image_ = img;
    imagePath_ = path;
    last_.reset();
    originalView_->setImage(matToQImage(img));
    annotatedView_->clearImage();
    imageInfo_->setText(QStringLiteral("%1\n%2 × %3 px · %4 KB").arg(QFileInfo(path).fileName()).arg(img.cols).arg(img.rows)
                            .arg(QFileInfo(path).size() / 1024));
    verdictLabel_->setText("—");
    verdictLabel_->setStyleSheet("background:#16263a; color:#7f9cb2;");
    verdictReason_->clear();
    runButton_->setEnabled(pipeline_ != nullptr);
    saveButton_->setEnabled(false);
    exportButton_->setEnabled(false);
    statusBar()->showMessage("Loaded " + path, 5000);
    return true;
}

InspectionJob MainWindow::runJob(const QString& path, const cv::Mat& image) {
    InspectionJob job;
    job.result = image.empty() ? pipeline_->inspect_file(path.toStdString()) : pipeline_->inspect(image, path.toStdString());
    cv::Mat src = image.empty() ? cv::imread(path.toStdString(), cv::IMREAD_COLOR) : image;
    if (job.result.ok() && !src.empty()) {
        job.annotated = pipeline_->render(src, job.result, {});
        const QString stamp = QDateTime::currentDateTime().toString("yyyyMMdd_HHmmss_zzz");
        const QString dir = outputDir() + "/annotated";
        QDir().mkpath(dir);
        job.annotatedPath = dir + "/" + stamp + "_" + QFileInfo(path).completeBaseName() + ".png";
        if (!cv::imwrite(job.annotatedPath.toStdString(), job.annotated)) job.annotatedPath.clear();
    }
    idi::append_history(historyPath().toStdString(), job.result, job.annotatedPath.toStdString());
    return job;
}

void MainWindow::startInspection() {
    if (busy_) return;
    if (!pipeline_) { QMessageBox::critical(this, "Models not loaded", modelError_); return; }
    if (image_.empty()) { QMessageBox::information(this, "No image", "Select an image first."); return; }
    setBusy(true, "Inspecting " + QFileInfo(imagePath_).fileName() + " …");
    const QString path = imagePath_;
    const cv::Mat img = image_.clone();
    watcher_.setFuture(QtConcurrent::run([this, path, img] { return runJob(path, img); }));
}

bool MainWindow::runInspectionBlocking() {
    if (!pipeline_ || image_.empty() || busy_) return false;
    finishJob(runJob(imagePath_, image_), true);
    return last_ && last_->result.ok();
}

void MainWindow::startFolderInspection() {
    if (busy_ || !pipeline_) return;
    const QString start = QString::fromStdString(config_.resolve(config_.input_dir));
    const QString dir = QFileDialog::getExistingDirectory(this, "Select a folder of images", start);
    if (dir.isEmpty()) return;
    QStringList files;
    QDirIterator it(dir, {"*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff"}, QDir::Files);
    while (it.hasNext()) files << it.next();
    files.sort();
    if (files.isEmpty()) { QMessageBox::information(this, "No images", "The folder contains no supported images."); return; }
    cancelBatch_ = false;
    setBusy(true, QString("Batch inspection of %1 images …").arg(files.size()));
    progress_->setRange(0, static_cast<int>(files.size()));
    progress_->setValue(0);
    cancelButton_->setVisible(true);
    batchFuture_ = QtConcurrent::run([this, files] {
        int done = 0;
        for (const QString& f : files) {
            if (cancelBatch_) break;
            InspectionJob job = runJob(f, cv::Mat());
            ++done;
            QMetaObject::invokeMethod(this, [this, job, done, n = files.size()] {
                finishJob(job, true);
                progress_->setValue(done);
                statusBar()->showMessage(QString("Batch: %1 / %2").arg(done).arg(n));
            }, Qt::QueuedConnection);
        }
        QMetaObject::invokeMethod(this, [this, done, n = files.size()] {
            setBusy(false);
            cancelButton_->setVisible(false);
            statusBar()->showMessage(QString("Batch finished: %1 of %2 images inspected").arg(done).arg(n), 10000);
        }, Qt::QueuedConnection);
    });
}

void MainWindow::setBusy(bool busy, const QString& message) {
    busy_ = busy;
    for (auto* b : {selectButton_, folderButton_, runButton_}) b->setEnabled(!busy && (b == selectButton_ || pipeline_));
    if (!busy) runButton_->setEnabled(pipeline_ && !image_.empty());
    progress_->setVisible(busy);
    if (busy && !message.isEmpty()) {
        progress_->setRange(0, 0);
        statusBar()->showMessage(message);
    }
    if (busy) QApplication::setOverrideCursor(Qt::BusyCursor); else QApplication::restoreOverrideCursor();
}

void MainWindow::finishJob(const InspectionJob& job, bool updateView) {
    ++sessionCount_;
    last_ = job;
    if (updateView) {
        if (QFileInfo(QString::fromStdString(job.result.image_path)) != QFileInfo(imagePath_)) {
            cv::Mat img = cv::imread(job.result.image_path, cv::IMREAD_COLOR);
            if (!img.empty()) {
                image_ = img;
                imagePath_ = QString::fromStdString(job.result.image_path);
                originalView_->setImage(matToQImage(img));
                imageInfo_->setText(QStringLiteral("%1\n%2 × %3 px").arg(QFileInfo(imagePath_).fileName()).arg(img.cols).arg(img.rows));
            }
        }
        const auto& r = job.result;
        const QString v = idi::to_string(r.verdict);
        verdictLabel_->setText(v);
        verdictLabel_->setStyleSheet(QString("background:%1; color:#061018;").arg(verdictColor(v)));
        verdictReason_->setText(QString::fromStdString(r.verdict_reason));
        if (r.classification) {
            classLabel_->setText(QString("%1  ·  %2").arg(QString::fromStdString(r.classification->label), pct(r.classification->confidence)));
            QStringList names;
            QVector<double> vals;
            for (size_t i = 0; i < r.classification->probabilities.size(); ++i) {
                names << (i < config_.classes.size() ? QString::fromStdString(config_.classes[i]) : QString::number(i));
                vals << r.classification->probabilities[i];
            }
            probChart_->setData(names, vals, 1.0, true);
            probChart_->setHighlight(r.classification->class_id);
        } else {
            classLabel_->setText("Classifier disabled");
            probChart_->setData({}, {});
        }
        if (r.segmentation)
            segLabel_->setText(QString("%1 region(s) · defect area %2 of the image")
                                   .arg(r.segmentation->regions.size()).arg(pct(r.segmentation->defect_area_fraction, 2)));
        else
            segLabel_->setText("Segmentation disabled");
        timingLabel_->setText(QString("Detection %1 ms · Classification %2 ms · Segmentation %3 ms\nTotal model time %4 ms (%5 FPS)")
                                  .arg(r.timing.detect_ms, 0, 'f', 1).arg(r.timing.classify_ms, 0, 'f', 1)
                                  .arg(r.timing.segment_ms, 0, 'f', 1).arg(r.timing.total_ms, 0, 'f', 1)
                                  .arg(r.timing.total_ms > 0 ? 1000.0 / r.timing.total_ms : 0.0, 0, 'f', 1));
        if (!r.ok()) {
            annotatedView_->clearImage();
            statusBar()->showMessage("Inspection failed: " + QString::fromStdString(r.error), 10000);
        } else {
            rerender();
            statusBar()->showMessage(QString("Inspection complete: %1, %2 detection(s), %3 ms")
                                         .arg(v).arg(r.detections.size()).arg(r.timing.total_ms, 0, 'f', 1), 8000);
        }
        saveButton_->setEnabled(r.ok());
        exportButton_->setEnabled(true);
    }
    updateResultTables();
    loadHistory();
    refreshDashboard();
}

void MainWindow::rerender() {
    if (!last_ || !pipeline_ || image_.empty() || !last_->result.ok()) return;
    annotatedView_->setImage(matToQImage(pipeline_->render(image_, last_->result, renderOptions())));
}

void MainWindow::updateResultTables() {
    detTable_->setRowCount(0);
    regionTable_->setRowCount(0);
    if (!last_) return;
    const auto& r = last_->result;
    resultsHeader_->setText(QString("Image: %1   ·   Verdict: %2   ·   %3 detection(s)   ·   %4")
                                .arg(QString::fromStdString(r.image_path), idi::to_string(r.verdict))
                                .arg(r.detections.size()).arg(QString::fromStdString(r.timestamp)));
    for (const auto& d : r.detections) {
        const int row = detTable_->rowCount();
        detTable_->insertRow(row);
        const QString status = d.confidence >= config_.policy.fail_confidence ? "FAIL"
                               : d.confidence >= config_.policy.review_confidence ? "REVIEW" : "INFO";
        detTable_->setItem(row, 0, cell(QString::number(d.id)));
        detTable_->setItem(row, 1, cell(QString::fromStdString(d.label)));
        detTable_->setItem(row, 2, cell(pct(d.confidence)));
        detTable_->setItem(row, 3, cell(QString::number(d.box.x, 'f', 1)));
        detTable_->setItem(row, 4, cell(QString::number(d.box.y, 'f', 1)));
        detTable_->setItem(row, 5, cell(QString::number(d.box.width, 'f', 1)));
        detTable_->setItem(row, 6, cell(QString::number(d.box.height, 'f', 1)));
        detTable_->setItem(row, 7, cell(QString::fromStdString(r.timestamp)));
        detTable_->setItem(row, 8, cell(status, verdictColor(status == "INFO" ? "" : status)));
    }
    if (r.segmentation) {
        const double total = static_cast<double>(r.image_size.area());
        for (const auto& g : r.segmentation->regions) {
            const int row = regionTable_->rowCount();
            regionTable_->insertRow(row);
            const QStringList vals = {QString::number(g.id), QString::number(g.box.x), QString::number(g.box.y),
                                      QString::number(g.box.width), QString::number(g.box.height), QString::number(g.area_px),
                                      pct(total > 0 ? g.area_px / total : 0, 2)};
            for (int c = 0; c < vals.size(); ++c) regionTable_->setItem(row, c, cell(vals[c]));
        }
    }
}

int MainWindow::resultRowCount() const { return detTable_->rowCount(); }
int MainWindow::historyRowCount() const { return historyTable_->rowCount(); }
QString MainWindow::verdictText() const { return verdictLabel_->text(); }

bool MainWindow::saveAnnotated(const QString& path) {
    if (!last_ || !pipeline_ || image_.empty() || !last_->result.ok()) return false;
    const cv::Mat out = pipeline_->render(image_, last_->result, renderOptions());
    try {
        return cv::imwrite(path.toStdString(), out);
    } catch (const cv::Exception&) {
        return false;   // e.g. unsupported extension
    }
}

// ------------------------------------------------------------------------------ reports
QString MainWindow::reportHtml(const InspectionJob& job) const {
    const auto& r = job.result;
    QString h;
    QTextStream s(&h);
    s << "<html><body style='font-family:sans-serif; color:#111;'>";
    s << "<h2 style='color:#0b6f69;'>Surface Defect Inspection Report</h2>";
    s << "<p><b>Image:</b> " << QString::fromStdString(r.image_path).toHtmlEscaped() << "<br><b>Timestamp:</b> "
      << QString::fromStdString(r.timestamp) << "<br><b>Image size:</b> " << r.image_size.width << " × " << r.image_size.height
      << " px<br><b>Verdict:</b> <span style='font-weight:bold;'>" << idi::to_string(r.verdict) << "</span> — "
      << QString::fromStdString(r.verdict_reason).toHtmlEscaped() << "</p>";
    if (r.classification)
        s << "<p><b>Defect type (classifier):</b> " << QString::fromStdString(r.classification->label) << " ("
          << pct(r.classification->confidence) << ")</p>";
    if (r.segmentation)
        s << "<p><b>Segmentation:</b> " << r.segmentation->regions.size() << " region(s), defect area "
          << pct(r.segmentation->defect_area_fraction, 2) << "</p>";
    s << "<p><b>Model time:</b> " << QString::number(r.timing.total_ms, 'f', 1) << " ms (detection "
      << QString::number(r.timing.detect_ms, 'f', 1) << ", classification " << QString::number(r.timing.classify_ms, 'f', 1)
      << ", segmentation " << QString::number(r.timing.segment_ms, 'f', 1) << ")</p>";
    s << "<h3>Detections</h3><table border='1' cellspacing='0' cellpadding='4'><tr><th>ID</th><th>Class</th><th>Confidence</th>"
         "<th>x</th><th>y</th><th>w</th><th>h</th></tr>";
    for (const auto& d : r.detections)
        s << "<tr><td>" << d.id << "</td><td>" << QString::fromStdString(d.label) << "</td><td>" << pct(d.confidence) << "</td><td>"
          << QString::number(d.box.x, 'f', 1) << "</td><td>" << QString::number(d.box.y, 'f', 1) << "</td><td>"
          << QString::number(d.box.width, 'f', 1) << "</td><td>" << QString::number(d.box.height, 'f', 1) << "</td></tr>";
    if (r.detections.empty()) s << "<tr><td colspan='7'>No detections above the confidence threshold</td></tr>";
    s << "</table>";
    if (!job.annotated.empty()) s << "<h3>Annotated image</h3><img src='annotated.png' width='520'>";
    s << "<p style='font-size:9pt; color:#8a5a00;'>Prototype decision policy (fail ≥ " << pct(config_.policy.fail_confidence, 0)
      << ", review ≥ " << pct(config_.policy.review_confidence, 0)
      << "). This report is not an industrial safety certification; a qualified inspector must confirm the disposition.</p>";
    s << "<p style='font-size:9pt; color:#555;'>Models: " << QString::fromStdString(config_.detector.version) << ", "
      << QString::fromStdString(config_.classifier.version) << ", " << QString::fromStdString(config_.segmenter.version) << "</p>";
    s << "</body></html>";
    return h;
}

bool MainWindow::exportReport(const QString& path) {
    if (!last_) return false;
    const QString ext = QFileInfo(path).suffix().toLower();
    QDir().mkpath(QFileInfo(path).absolutePath());
    if (ext == "json") {
        const auto doc = QJsonDocument::fromJson(QByteArray::fromStdString(
            idi::to_json(last_->result, last_->annotatedPath.toStdString(), config_.classes)));
        QFile f(path);
        if (!f.open(QIODevice::WriteOnly)) return false;
        return f.write(doc.toJson(QJsonDocument::Indented)) > 0;
    }
    if (ext == "csv") return idi::write_text_file(path.toStdString(), idi::to_csv({last_->result}));
    if (ext == "pdf") {
        QPdfWriter writer(path);
        writer.setPageSize(QPageSize(QPageSize::A4));
        writer.setTitle("Surface Defect Inspection Report");
        QTextDocument doc;
        if (!last_->annotated.empty())
            doc.addResource(QTextDocument::ImageResource, QUrl("annotated.png"), QVariant(matToQImage(last_->annotated)));
        doc.setHtml(reportHtml(*last_));
        doc.print(&writer);
        return QFileInfo(path).size() > 0;
    }
    return false;
}

bool MainWindow::exportHistory(const QString& path) {
    QFile in(historyPath());
    QJsonArray all;
    if (in.open(QIODevice::ReadOnly)) {
        while (!in.atEnd()) {
            const auto doc = QJsonDocument::fromJson(in.readLine());
            if (doc.isObject()) all.append(doc.object());
        }
    }
    QFile out(path);
    if (!out.open(QIODevice::WriteOnly | QIODevice::Truncate)) return false;
    if (QFileInfo(path).suffix().toLower() == "json") return out.write(QJsonDocument(all).toJson(QJsonDocument::Indented)) >= 0;
    QTextStream s(&out);
    s << "timestamp,image,verdict,detections,top_class,top_confidence,classifier_label,classifier_confidence,defect_area_fraction,"
         "total_ms,annotated_image\n";
    auto q = [](const QString& v) { return v.contains(',') || v.contains('"') ? "\"" + QString(v).replace("\"", "\"\"") + "\"" : v; };
    for (const auto& v : all) {
        const QJsonObject o = v.toObject();
        const QJsonArray dets = o["detections"].toArray();
        QString topCls;
        double topConf = 0;
        for (const auto& d : dets)
            if (d.toObject()["confidence"].toDouble() > topConf) {
                topConf = d.toObject()["confidence"].toDouble();
                topCls = d.toObject()["label"].toString();
            }
        const QJsonObject c = o["classification"].toObject();
        s << o["timestamp"].toString() << ',' << q(o["image"].toString()) << ',' << o["verdict"].toString() << ',' << dets.size() << ','
          << topCls << ',' << (dets.isEmpty() ? QString() : QString::number(topConf, 'f', 4)) << ',' << c["label"].toString() << ','
          << (c.isEmpty() ? QString() : QString::number(c["confidence"].toDouble(), 'f', 4)) << ','
          << (o.contains("segmentation") ? QString::number(o["segmentation"].toObject()["defect_area_fraction"].toDouble(), 'f', 6) : QString())
          << ',' << QString::number(o["timing_ms"].toObject()["total"].toDouble(), 'f', 2) << ',' << q(o["annotated_image"].toString()) << '\n';
    }
    return s.status() == QTextStream::Ok;
}

// ------------------------------------------------------------------------------ history/dashboard
void MainWindow::loadHistory() {
    history_ = QJsonArray();
    QFile f(historyPath());
    if (f.open(QIODevice::ReadOnly)) {
        while (!f.atEnd()) {
            const auto doc = QJsonDocument::fromJson(f.readLine());
            if (doc.isObject()) history_.append(doc.object());
        }
    }
    const QString filter = historyFilter_->currentIndex() > 0 ? historyFilter_->currentText() : QString();
    historyTable_->setRowCount(0);
    for (int i = static_cast<int>(history_.size()) - 1; i >= 0; --i) {
        const QJsonObject o = history_[i].toObject();
        const QString v = o["verdict"].toString();
        if (!filter.isEmpty() && v != filter) continue;
        const QJsonArray dets = o["detections"].toArray();
        QString topCls;
        double topConf = 0;
        for (const auto& d : dets)
            if (d.toObject()["confidence"].toDouble() > topConf) {
                topConf = d.toObject()["confidence"].toDouble();
                topCls = d.toObject()["label"].toString();
            }
        const QJsonObject c = o["classification"].toObject();
        const int row = historyTable_->rowCount();
        historyTable_->insertRow(row);
        auto* t = cell(o["timestamp"].toString());
        t->setData(Qt::UserRole, o["annotated_image"].toString());
        historyTable_->setItem(row, 0, t);
        auto* im = cell(QFileInfo(o["image"].toString()).fileName());
        im->setData(Qt::UserRole, o["image"].toString());
        im->setToolTip(o["image"].toString());
        historyTable_->setItem(row, 1, im);
        historyTable_->setItem(row, 2, cell(v, verdictColor(v)));
        historyTable_->setItem(row, 3, cell(QString::number(dets.size())));
        historyTable_->setItem(row, 4, cell(topCls));
        historyTable_->setItem(row, 5, cell(dets.isEmpty() ? "—" : pct(topConf)));
        historyTable_->setItem(row, 6, cell(c.isEmpty() ? "—" : c["label"].toString() + " (" + pct(c["confidence"].toDouble()) + ")"));
        historyTable_->setItem(row, 7, cell(o.contains("segmentation") ? pct(o["segmentation"].toObject()["defect_area_fraction"].toDouble(), 2) : "—"));
        historyTable_->setItem(row, 8, cell(QString::number(o["timing_ms"].toObject()["total"].toDouble(), 'f', 1)));
    }
}

void MainWindow::refreshDashboard() {
    int defects = 0, pass = 0, review = 0, fail = 0;
    double sumMs = 0, maxConf = 0;
    int timed = 0;
    std::map<QString, int> perClass;
    for (const QString& c : [this] { QStringList l; for (const auto& s : config_.classes) l << QString::fromStdString(s); return l; }())
        perClass[c] = 0;
    for (const auto& v : history_) {
        const QJsonObject o = v.toObject();
        const QJsonArray dets = o["detections"].toArray();
        defects += static_cast<int>(dets.size());
        for (const auto& d : dets) {
            perClass[d.toObject()["label"].toString()]++;
            maxConf = std::max(maxConf, d.toObject()["confidence"].toDouble());
        }
        const QString vd = o["verdict"].toString();
        pass += vd == "PASS";
        review += vd == "REVIEW";
        fail += vd == "FAIL";
        if (vd != "ERROR") { sumMs += o["timing_ms"].toObject()["total"].toDouble(); ++timed; }
    }
    kTotal_->setValue(QString::number(history_.size()), QString("%1 this session").arg(sessionCount_));
    kDefects_->setValue(QString::number(defects), history_.isEmpty() ? QString() : QString("%1 per image on average")
                                                                                       .arg(double(defects) / history_.size(), 0, 'f', 2));
    if (!history_.isEmpty()) {
        const QJsonObject lastRec = history_.last().toObject();
        double top = 0;
        for (const auto& d : lastRec["detections"].toArray()) top = std::max(top, d.toObject()["confidence"].toDouble());
        kTop_->setValue(lastRec["detections"].toArray().isEmpty() ? "—" : pct(top), "Highest in history: " + pct(maxConf));
        const double ms = lastRec["timing_ms"].toObject()["total"].toDouble();
        kTime_->setValue(QString::number(ms, 'f', 1) + " ms",
                         timed ? QString("Mean %1 ms · ≈%2 FPS").arg(sumMs / timed, 0, 'f', 1).arg(sumMs > 0 ? 1000.0 * timed / sumMs : 0, 0, 'f', 1)
                               : QString());
        const QString thumb = lastRec["annotated_image"].toString();
        QImage img(thumb);
        if (!img.isNull()) lastThumb_->setImage(img); else lastThumb_->clearImage();
    } else {
        kTop_->setValue("—", "No inspections yet");
        kTime_->setValue("—");
        lastThumb_->clearImage();
    }
    kVerdicts_->setValue(QString("%1 / %2 / %3").arg(pass).arg(review).arg(fail), "Prototype policy decisions");
    if (pipeline_) {
        kModel_->setValue("Ready", QString::fromStdString(pipeline_->detector().model().provider()).remove("ExecutionProvider") + " · " +
                                       QString::fromStdString(config_.detector.version));
        kModel_->setAccent(theme::kPass);
    } else {
        kModel_->setValue("Error", modelError_.left(90));
        kModel_->setAccent(theme::kFail);
    }
    QStringList names;
    QVector<double> vals;
    for (const auto& [k, v] : perClass) { names << k; vals << v; }
    classChart_->setData(names, vals);
    recentTable_->setRowCount(0);
    for (int i = static_cast<int>(history_.size()) - 1; i >= 0 && recentTable_->rowCount() < 10; --i) {
        const QJsonObject o = history_[i].toObject();
        const QJsonArray dets = o["detections"].toArray();
        QString topCls;
        double topConf = 0;
        for (const auto& d : dets)
            if (d.toObject()["confidence"].toDouble() > topConf) { topConf = d.toObject()["confidence"].toDouble(); topCls = d.toObject()["label"].toString(); }
        const int row = recentTable_->rowCount();
        recentTable_->insertRow(row);
        const QString v = o["verdict"].toString();
        recentTable_->setItem(row, 0, cell(o["timestamp"].toString()));
        recentTable_->setItem(row, 1, cell(QFileInfo(o["image"].toString()).fileName()));
        recentTable_->setItem(row, 2, cell(v, verdictColor(v)));
        recentTable_->setItem(row, 3, cell(QString::number(dets.size())));
        recentTable_->setItem(row, 4, cell(topCls.isEmpty() ? "—" : topCls));
        recentTable_->setItem(row, 5, cell(dets.isEmpty() ? "—" : pct(topConf)));
        recentTable_->setItem(row, 6, cell(QString::number(o["timing_ms"].toObject()["total"].toDouble(), 'f', 1)));
    }
}

// ------------------------------------------------------------------------------ model info / evaluation
void MainWindow::refreshModelInfo() {
    if (!modelInfoHost_) return;
    auto* layout = static_cast<QVBoxLayout*>(modelInfoHost_->layout());
    while (auto* item = layout->takeAt(0)) {
        if (item->widget()) item->widget()->deleteLater();
        delete item;
    }
    const QJsonObject manifest = readJson(QString::fromStdString(config_.resolve("models/deploy/manifest.json")));
    if (!pipeline_) {
        layout->addWidget(label("Models are not loaded: " + modelError_, "muted"));
        layout->addStretch();
        return;
    }
    auto addModel = [&](const QString& role, const QString& key, const idi::OnnxModel& m, const QString& version, const QString& extra) {
        auto* p = panel();
        auto* g = new QGridLayout(p);
        g->setHorizontalSpacing(18);
        g->addWidget(label(role.toUpper(), "sectionTitle"), 0, 0, 1, 4);
        const QJsonObject info = manifest[key].toObject();
        QStringList metrics;
        const QJsonObject mo = info["test_metrics"].toObject();
        for (auto it = mo.begin(); it != mo.end(); ++it)
            metrics << it.key() + " = " + (it.value().isDouble() ? QString::number(it.value().toDouble(), 'f', 4) : it.value().toString());
        QString ins, outs;
        for (const auto& t : m.inputs()) ins += QString::fromStdString(t.name + " " + idi::shape_to_string(t.shape)) + "  ";
        for (const auto& t : m.outputs()) outs += QString::fromStdString(t.name + " " + idi::shape_to_string(t.shape)) + "  ";
        const QList<QPair<QString, QString>> rows = {
            {"Loaded model", QString::fromStdString(m.path())},
            {"Architecture", info["architecture"].toString(version)},
            {"Model version", version},
            {"Training data", info["dataset"].toString("—")},
            {"Input tensor", ins},
            {"Output tensor", outs},
            {"Classes", extra},
            {"Inference device", QString::fromStdString(m.provider()) +
                                     (m.fallback_reason().empty() ? QString() : " (" + QString::fromStdString(m.fallback_reason()) + ")")},
            {"File size", QString::number(m.file_size() / 1048576.0, 'f', 2) + " MB"},
            {"Held-out test metrics", metrics.isEmpty() ? "No manifest entry (models/deploy/manifest.json)" : metrics.join("   ·   ")},
            {"Metric source", info["source"].toString("—")}};
        int r = 1;
        for (const auto& [k, v] : rows) {
            auto* kl = label(k, "muted");
            auto* vl = label(v);
            vl->setWordWrap(true);
            vl->setTextInteractionFlags(Qt::TextSelectableByMouse);
            g->addWidget(kl, r, 0, Qt::AlignTop);
            g->addWidget(vl, r, 1);
            ++r;
        }
        g->setColumnStretch(1, 1);
        layout->addWidget(p);
    };
    QStringList cls;
    for (const auto& c : config_.classes) cls << QString::fromStdString(c);
    const QString clsText = QString("%1: %2").arg(cls.size()).arg(cls.join(", "));
    addModel("Detector", "detector", pipeline_->detector().model(), QString::fromStdString(config_.detector.version), clsText);
    if (pipeline_->classifier())
        addModel("Classifier", "classifier", pipeline_->classifier()->model(), QString::fromStdString(config_.classifier.version), clsText);
    if (pipeline_->segmenter())
        addModel("Segmenter", "segmenter", pipeline_->segmenter()->model(), QString::fromStdString(config_.segmenter.version),
                 "1: defect region (binary, union of Severstal classes 1–4)");
    QStringList providers;
    for (const auto& p : idi::available_providers()) providers << QString::fromStdString(p);
    layout->addWidget(label("ONNX Runtime providers in this build: " + providers.join(", ") + "   ·   ORT " +
                            QString::fromStdString(Ort::GetVersionString()), "muted"));
    layout->addStretch();
}

void MainWindow::refreshEvaluation() {
    const QString evalDir = QString::fromStdString(config_.resolve(config_.evaluation_dir));
    const QString summaryPath = evalDir + "/summary.json";
    const QJsonObject s = readJson(summaryPath);
    if (s.isEmpty()) {
        evalSource_->setText("No evaluation summary found at " + summaryPath +
                             ". Run: python evaluation/build_summary.py (after idi_evaluate).");
        evalNotes_->setHtml("<p style='color:#7f9cb2'>No measured results available.</p>");
    } else {
        evalSource_->setText("Source: " + summaryPath + "   ·   generated " + s["generated"].toString());
        QString html = "<style>table{border-collapse:collapse;margin-bottom:14px;} th{background:#14283d;color:#8fb3c9;padding:5px 8px;"
                       "text-align:left;} td{padding:4px 8px;border-bottom:1px solid #1a2f45;color:#e6f1f7;} h3{color:#22d3c5;font-size:13px;}"
                       " p{color:#9db8cb;}</style>";
        for (const auto& secV : s["sections"].toArray()) {
            const QJsonObject sec = secV.toObject();
            html += "<h3>" + sec["title"].toString().toHtmlEscaped() + "</h3><table width='100%'><tr>";
            for (const auto& c : sec["columns"].toArray()) html += "<th>" + c.toString().toHtmlEscaped() + "</th>";
            html += "</tr>";
            for (const auto& rowV : sec["rows"].toArray()) {
                html += "<tr>";
                for (const auto& c : rowV.toArray())
                    html += "<td>" + (c.isDouble() ? QString::number(c.toDouble(), 'f', 4) : c.toString().toHtmlEscaped()) + "</td>";
                html += "</tr>";
            }
            html += "</table>";
            if (sec.contains("note")) html += "<p>" + sec["note"].toString().toHtmlEscaped() + "</p>";
        }
        evalNotes_->setHtml(html);
    }
    const QString current = figureCombo_->currentData().toString();
    figureCombo_->blockSignals(true);
    figureCombo_->clear();
    QDirIterator it(evalDir + "/figures", {"*.png"}, QDir::Files);
    QStringList figs;
    while (it.hasNext()) figs << it.next();
    figs.sort();
    for (const auto& f : figs) figureCombo_->addItem(QFileInfo(f).completeBaseName().replace('_', ' '), f);
    const int idx = std::max(0, static_cast<int>(figureCombo_->findData(current)));
    figureCombo_->blockSignals(false);
    if (figureCombo_->count()) {
        figureCombo_->setCurrentIndex(idx);
        QImage img(figureCombo_->currentData().toString());
        if (!img.isNull()) figureView_->setImage(img);
    } else {
        figureView_->clearImage();
    }
}
