#pragma once
// Main application window: Dashboard, Inspection, Results, Model Info, Evaluation, History, Settings.
#include "idi/pipeline.hpp"

#include <QFutureWatcher>
#include <QJsonArray>
#include <QJsonObject>
#include <QMainWindow>

#include <atomic>
#include <memory>
#include <optional>

class QCheckBox;
class QComboBox;
class QDoubleSpinBox;
class QLabel;
class QLineEdit;
class QListWidget;
class QProgressBar;
class QPushButton;
class QSpinBox;
class QStackedWidget;
class QTableWidget;
class QTextBrowser;
class QVBoxLayout;
class ImageView;
class KpiCard;
class BarChart;

struct InspectionJob {
    idi::InspectionResult result;
    cv::Mat annotated;
    QString annotatedPath;
};

class MainWindow : public QMainWindow {
    Q_OBJECT
public:
    explicit MainWindow(const QString& configPath, QWidget* parent = nullptr);
    ~MainWindow() override;

    // Programmatic API (used by menus, buttons and the automated GUI test).
    bool modelsReady() const { return pipeline_ != nullptr; }
    QString modelError() const { return modelError_; }
    bool loadImage(const QString& path);
    bool runInspectionBlocking();
    const idi::InspectionResult* lastResult() const { return last_ ? &last_->result : nullptr; }
    bool saveAnnotated(const QString& path);
    bool exportReport(const QString& path);          // .json / .csv / .pdf
    bool exportHistory(const QString& path);         // .json / .csv
    int resultRowCount() const;
    int historyRowCount() const;
    QString verdictText() const;
    void showPage(int index);

private:
    enum Page { Dashboard, Inspection, Results, ModelInfo, Evaluation, History, Settings };
    QWidget* buildDashboard();
    QWidget* buildInspection();
    QWidget* buildResults();
    QWidget* buildModelInfo();
    QWidget* buildEvaluation();
    QWidget* buildHistory();
    QWidget* buildSettings();
    QWidget* pageShell(const QString& title, const QString& subtitle, QVBoxLayout** body);

    void reloadModels();
    void applySettingsToConfig(bool& needsReload);
    void loadSettingsFromConfig();
    void startInspection();
    void startFolderInspection();
    InspectionJob runJob(const QString& path, const cv::Mat& image);
    void finishJob(const InspectionJob& job, bool updateView);
    void rerender();
    void updateResultTables();
    void loadHistory();
    void refreshDashboard();
    void refreshModelInfo();
    void refreshEvaluation();
    void setBusy(bool busy, const QString& message = {});
    QString outputDir() const;
    QString historyPath() const;
    QString reportHtml(const InspectionJob& job) const;

    QString configPath_;
    idi::AppConfig config_;
    std::unique_ptr<idi::InspectionPipeline> pipeline_;
    QString modelError_;
    cv::Mat image_;
    QString imagePath_;
    std::optional<InspectionJob> last_;
    QJsonArray history_;
    QFutureWatcher<InspectionJob> watcher_;
    QFuture<void> batchFuture_;
    std::atomic<bool> cancelBatch_{false};
    idi::RenderOptions renderOptions() const;
    bool busy_ = false;
    int sessionCount_ = 0;

    // shell
    QListWidget* nav_ = nullptr;
    QStackedWidget* stack_ = nullptr;
    QLabel* headerStatus_ = nullptr;
    QProgressBar* progress_ = nullptr;
    QPushButton* cancelButton_ = nullptr;
    // dashboard
    KpiCard *kTotal_{}, *kDefects_{}, *kTop_{}, *kModel_{}, *kTime_{}, *kVerdicts_{};
    BarChart* classChart_ = nullptr;
    QTableWidget* recentTable_ = nullptr;
    ImageView* lastThumb_ = nullptr;
    // inspection
    ImageView *originalView_{}, *annotatedView_{};
    QPushButton *selectButton_{}, *folderButton_{}, *runButton_{}, *saveButton_{}, *exportButton_{};
    QCheckBox *showBoxes_{}, *showLabels_{}, *showSeg_{};
    QLabel *verdictLabel_{}, *verdictReason_{}, *imageInfo_{}, *timingLabel_{}, *classLabel_{}, *segLabel_{};
    BarChart* probChart_ = nullptr;
    // results
    QTableWidget *detTable_{}, *regionTable_{};
    QLabel* resultsHeader_ = nullptr;
    // model info / evaluation
    QWidget* modelInfoHost_ = nullptr;
    QComboBox* figureCombo_ = nullptr;
    ImageView* figureView_ = nullptr;
    QLabel* evalSource_ = nullptr;
    QTextBrowser* evalNotes_ = nullptr;
    // history
    QTableWidget* historyTable_ = nullptr;
    QComboBox* historyFilter_ = nullptr;
    // settings
    QDoubleSpinBox *sConf_{}, *sNms_{}, *sReview_{}, *sFail_{}, *sArea_{}, *sPixel_{}, *sDecision_{};
    QComboBox *sDetector_{}, *sClassifier_{}, *sSegmenter_{}, *sDevice_{}, *sSource_{};
    QCheckBox *sClsEnabled_{}, *sSegEnabled_{};
    QSpinBox* sThreads_ = nullptr;
    QLineEdit *sInput_{}, *sOutput_{};
};
