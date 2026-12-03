#include "widgets.hpp"

#include <QPainter>
#include <QPainterPath>
#include <QVBoxLayout>

#include <opencv2/imgproc.hpp>

#include <algorithm>

QImage matToQImage(const cv::Mat& m) {
    if (m.empty()) return {};
    cv::Mat rgb;
    if (m.channels() == 1) cv::cvtColor(m, rgb, cv::COLOR_GRAY2RGB);
    else if (m.channels() == 4) cv::cvtColor(m, rgb, cv::COLOR_BGRA2RGB);
    else cv::cvtColor(m, rgb, cv::COLOR_BGR2RGB);
    return QImage(rgb.data, rgb.cols, rgb.rows, static_cast<int>(rgb.step), QImage::Format_RGB888).copy();
}

// ------------------------------------------------------------------ ImageView
ImageView::ImageView(const QString& placeholder, QWidget* parent) : QLabel(parent), placeholder_(placeholder) {
    setObjectName("imageView");
    setAlignment(Qt::AlignCenter);
    setMinimumSize(260, 200);
    setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Expanding);
    setText(placeholder_);
}

void ImageView::setImage(const QImage& image) {
    pixmap_ = QPixmap::fromImage(image);
    rescale();
}

void ImageView::clearImage() {
    pixmap_ = QPixmap();
    setPixmap(QPixmap());
    setText(placeholder_);
}

void ImageView::resizeEvent(QResizeEvent* e) {
    QLabel::resizeEvent(e);
    rescale();
}

void ImageView::rescale() {
    if (pixmap_.isNull()) return;
    const QSize target = contentsRect().size() - QSize(8, 8);
    if (target.width() < 10 || target.height() < 10) return;
    setPixmap(pixmap_.scaled(target, Qt::KeepAspectRatio, Qt::SmoothTransformation));
}

// ------------------------------------------------------------------ KpiCard
KpiCard::KpiCard(const QString& caption, QWidget* parent) : QFrame(parent) {
    setObjectName("kpiCard");
    auto* l = new QVBoxLayout(this);
    l->setContentsMargins(16, 12, 16, 12);
    l->setSpacing(2);
    auto* c = new QLabel(caption.toUpper());
    c->setObjectName("kpiCaption");
    value_ = new QLabel(QStringLiteral("—"));
    value_->setObjectName("kpiValue");
    hint_ = new QLabel;
    hint_->setObjectName("kpiHint");
    hint_->setWordWrap(true);
    l->addWidget(c);
    l->addWidget(value_);
    l->addWidget(hint_);
    l->addStretch();
    setMinimumWidth(150);
}

void KpiCard::setValue(const QString& v, const QString& hint) {
    value_->setText(v);
    hint_->setText(hint);
}

void KpiCard::setAccent(const QString& color) { value_->setStyleSheet(QStringLiteral("color:%1;").arg(color)); }

// ------------------------------------------------------------------ BarChart
BarChart::BarChart(QWidget* parent) : QWidget(parent) { setMinimumHeight(160); }

void BarChart::setData(const QStringList& labels, const QVector<double>& values, double maxValue, bool percent) {
    labels_ = labels;
    values_ = values;
    percent_ = percent;
    max_ = maxValue > 0 ? maxValue : std::max(1.0, values.isEmpty() ? 1.0 : *std::max_element(values.begin(), values.end()));
    update();
}

void BarChart::paintEvent(QPaintEvent*) {
    QPainter p(this);
    p.setRenderHint(QPainter::Antialiasing);
    const QRectF r = rect().adjusted(4, 4, -4, -4);
    double top = r.top();
    if (!title_.isEmpty()) {
        p.setPen(QColor("#8fb3c9"));
        QFont f = font();
        f.setBold(true);
        p.setFont(f);
        p.drawText(QRectF(r.left(), top, r.width(), 20), Qt::AlignLeft | Qt::AlignVCenter, title_);
        top += 26;
    }
    if (labels_.isEmpty()) {
        p.setPen(QColor("#5f7d92"));
        p.drawText(QRectF(r.left(), top, r.width(), r.bottom() - top), Qt::AlignCenter, QStringLiteral("No data yet"));
        return;
    }
    p.setFont(font());
    const int n = static_cast<int>(labels_.size());
    const double rowH = std::min(30.0, (r.bottom() - top) / n);
    const double labelW = std::min(140.0, r.width() * 0.38);
    const double valueW = 62;
    const double barW = std::max(10.0, r.width() - labelW - valueW - 12);
    for (int i = 0; i < n; ++i) {
        const double y = top + i * rowH;
        p.setPen(QColor(i == highlight_ ? "#e6f1f7" : "#a9c1d1"));
        p.drawText(QRectF(r.left(), y, labelW - 6, rowH), Qt::AlignRight | Qt::AlignVCenter, labels_[i]);
        const QRectF track(r.left() + labelW, y + rowH * 0.22, barW, rowH * 0.56);
        QPainterPath tp;
        tp.addRoundedRect(track, 4, 4);
        p.fillPath(tp, QColor("#1a2f45"));
        const double v = i < values_.size() ? values_[i] : 0;
        QRectF bar = track;
        bar.setWidth(std::max(0.0, std::min(1.0, v / max_)) * barW);
        if (bar.width() > 0.5) {
            QLinearGradient g(bar.topLeft(), bar.topRight());
            g.setColorAt(0, QColor(i == highlight_ ? "#2ef2c9" : "#1798a8"));
            g.setColorAt(1, QColor(i == highlight_ ? "#7ff7ff" : "#22d3c5"));
            QPainterPath bp;
            bp.addRoundedRect(bar, 4, 4);
            p.fillPath(bp, g);
        }
        p.setPen(QColor("#e6f1f7"));
        const QString txt = percent_ ? QString::number(100.0 * v, 'f', 1) + "%" : QString::number(v, 'g', 4);
        p.drawText(QRectF(track.right() + 6, y, valueW, rowH), Qt::AlignLeft | Qt::AlignVCenter, txt);
    }
}

// ------------------------------------------------------------------ Theme
QString theme::styleSheet() {
    return QStringLiteral(R"(
* { font-family: "Segoe UI", "Inter", "DejaVu Sans", sans-serif; font-size: 13px; }
QMainWindow, QWidget#root { background: #0a1420; }
QWidget { color: #e6f1f7; }
QWidget#page, QStackedWidget, QScrollArea, QScrollArea > QWidget > QWidget { background: #0a1420; }
QFrame#sidebar { background: #0d1a2a; border-right: 1px solid #1b3047; }
QLabel#brand { font-size: 17px; font-weight: 700; color: #f2fbff; padding: 4px 6px; }
QLabel#brandSub { color: #5fd8cc; font-size: 11px; letter-spacing: 1px; padding: 0 6px 12px 6px; }
QListWidget#nav { background: transparent; border: none; outline: none; }
QListWidget#nav::item { padding: 11px 14px; margin: 2px 6px; border-radius: 8px; color: #9db8cb; }
QListWidget#nav::item:hover { background: #13263b; color: #e6f1f7; }
QListWidget#nav::item:selected { background: #123a45; color: #4cf0e0; border-left: 3px solid #22d3c5; }
QLabel#pageTitle { font-size: 22px; font-weight: 700; color: #f2fbff; }
QLabel#pageSubtitle { color: #7f9cb2; font-size: 12px; }
QLabel#sectionTitle { color: #22d3c5; font-weight: 700; font-size: 12px; letter-spacing: 1px; }
QLabel#muted { color: #7f9cb2; }
QLabel#statusPill { background: #123a45; color: #4cf0e0; border-radius: 11px; padding: 4px 12px; font-weight: 600; }
QLabel#statusPillBad { background: #4a1d26; color: #ff8b97; border-radius: 11px; padding: 4px 12px; font-weight: 600; }
QFrame#panel, QFrame#kpiCard { background: #112033; border: 1px solid #1d3550; border-radius: 12px; }
QLabel#kpiCaption { color: #7f9cb2; font-size: 11px; font-weight: 600; letter-spacing: 1px; }
QLabel#kpiValue { color: #4cf0e0; font-size: 26px; font-weight: 700; }
QLabel#kpiHint { color: #6f8ca2; font-size: 11px; }
QLabel#imageView { background: #07101a; border: 1px solid #1d3550; border-radius: 10px; color: #4f6b80; }
QLabel#verdict { border-radius: 10px; padding: 12px 16px; font-size: 20px; font-weight: 800; }
QLabel#disclaimer { color: #c9a75a; font-size: 11px; }
QPushButton { background: #16304a; border: 1px solid #24486a; border-radius: 8px; padding: 9px 16px; color: #e6f1f7; font-weight: 600; }
QPushButton:hover { background: #1d3d5d; border-color: #2f6b8f; }
QPushButton:pressed { background: #12283e; }
QPushButton:disabled { background: #111d2b; color: #4d6377; border-color: #1a2b3d; }
QPushButton#primary { background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #13b3a6, stop:1 #22d3c5); color: #04211f; border: none; }
QPushButton#primary:hover { background: #3ee6d8; }
QPushButton#primary:disabled { background: #174a4a; color: #5b8a88; }
QPushButton#danger { background: #3a1a22; border-color: #6b2a37; color: #ff9aa5; }
QCheckBox { spacing: 6px; color: #b9cfde; }
QCheckBox::indicator { width: 16px; height: 16px; border-radius: 4px; border: 1px solid #2f5778; background: #0d1a2a; }
QCheckBox::indicator:checked { background: #22d3c5; border-color: #22d3c5; }
QTableWidget { background: #0f1d2e; alternate-background-color: #122437; border: 1px solid #1d3550; border-radius: 10px;
               gridline-color: #1a2f45; selection-background-color: #155060; selection-color: #ffffff; }
QHeaderView::section { background: #14283d; color: #8fb3c9; padding: 8px; border: none; border-bottom: 1px solid #22405e; font-weight: 700; }
QTableCornerButton::section { background: #14283d; border: none; }
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox { background: #0d1a2a; border: 1px solid #24486a; border-radius: 7px; padding: 6px 8px; color: #e6f1f7; }
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus { border-color: #22d3c5; }
QComboBox QAbstractItemView { background: #0f1d2e; border: 1px solid #24486a; selection-background-color: #155060; }
QProgressBar { background: #0d1a2a; border: 1px solid #24486a; border-radius: 6px; text-align: center; color: #e6f1f7; height: 16px; }
QProgressBar::chunk { background: #22d3c5; border-radius: 5px; }
QStatusBar { background: #0d1a2a; color: #8fb3c9; border-top: 1px solid #1b3047; }
QSplitter::handle { background: #0a1420; }
QScrollBar:vertical { background: #0a1420; width: 10px; } QScrollBar::handle:vertical { background: #22405e; border-radius: 5px; min-height: 24px; }
QScrollBar:horizontal { background: #0a1420; height: 10px; } QScrollBar::handle:horizontal { background: #22405e; border-radius: 5px; min-width: 24px; }
QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; }
QToolTip { background: #112033; color: #e6f1f7; border: 1px solid #22d3c5; }
QMenu { background: #112033; border: 1px solid #24486a; } QMenu::item:selected { background: #155060; }
QTextBrowser { background: #0f1d2e; border: 1px solid #1d3550; border-radius: 10px; }
)");
}
