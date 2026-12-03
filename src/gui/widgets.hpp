#pragma once
// Reusable dashboard widgets: aspect-preserving image view, KPI card and a painted bar chart.
#include <QFrame>
#include <QLabel>
#include <QPixmap>
#include <QString>
#include <QVector>
#include <QWidget>

#include <opencv2/core.hpp>

QImage matToQImage(const cv::Mat& bgr);

class ImageView : public QLabel {
public:
    explicit ImageView(const QString& placeholder, QWidget* parent = nullptr);
    void setImage(const QImage& image);
    void clearImage();
    bool hasImage() const { return !pixmap_.isNull(); }

protected:
    void resizeEvent(QResizeEvent* e) override;

private:
    void rescale();
    QPixmap pixmap_;
    QString placeholder_;
};

class KpiCard : public QFrame {
public:
    KpiCard(const QString& caption, QWidget* parent = nullptr);
    void setValue(const QString& value, const QString& hint = {});
    void setAccent(const QString& color);

private:
    QLabel* value_;
    QLabel* hint_;
};

class BarChart : public QWidget {
public:
    explicit BarChart(QWidget* parent = nullptr);
    void setData(const QStringList& labels, const QVector<double>& values, double maxValue = -1, bool percent = false);
    void setTitle(const QString& t) { title_ = t; update(); }
    void setHighlight(int index) { highlight_ = index; update(); }
    QSize sizeHint() const override { return {320, 220}; }

protected:
    void paintEvent(QPaintEvent*) override;

private:
    QString title_;
    QStringList labels_;
    QVector<double> values_;
    double max_ = 1;
    bool percent_ = false;
    int highlight_ = -1;
};

namespace theme {
inline constexpr const char* kAccent = "#22d3c5";
inline constexpr const char* kPass = "#3ddc84";
inline constexpr const char* kReview = "#f5b83d";
inline constexpr const char* kFail = "#ff5c6c";
QString styleSheet();
}  // namespace theme
