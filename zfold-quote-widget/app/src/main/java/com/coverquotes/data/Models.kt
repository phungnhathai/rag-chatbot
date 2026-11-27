package com.coverquotes.data

import kotlinx.serialization.Serializable

@Serializable
data class Quote(val id: Long, val text: String, val author: String = "")

enum class WidgetTheme(val label: String) {
    AUTO("Theo hệ thống (sáng/tối)"),
    LIGHT("Luôn sáng"),
    DARK("Luôn tối"),
    MATERIAL_YOU("Màu Material You"),
    CLEAR("Nền trong suốt, chữ trắng"),
}

enum class Align(val label: String) { START("Trái"), CENTER("Giữa"), END("Phải") }

data class SystemFont(val family: String, val label: String, val bold: Boolean = false)

/** Font có sẵn trong Android, không cần nhúng file font. "sans-serif" theo font hệ thống của Samsung. */
val SYSTEM_FONTS = listOf(
    SystemFont("sans-serif", "Mặc định hệ thống"),
    SystemFont("sans-serif-light", "Sans Light"),
    SystemFont("sans-serif-thin", "Sans Thin"),
    SystemFont("sans-serif-medium", "Sans Medium"),
    SystemFont("sans-serif-black", "Sans Black"),
    SystemFont("sans-serif-condensed", "Condensed"),
    SystemFont("sans-serif-condensed-light", "Condensed Light"),
    SystemFont("sans-serif-smallcaps", "Small Caps"),
    SystemFont("serif", "Serif"),
    SystemFont("monospace", "Monospace"),
    SystemFont("serif-monospace", "Serif Monospace"),
    SystemFont("casual", "Casual"),
    SystemFont("cursive", "Cursive"),
)

/** 0 = tắt tự đổi. Android không cho chạy định kỳ dưới 15 phút. */
val INTERVAL_OPTIONS = listOf(0, 15, 30, 60, 120, 180, 360, 720, 1440)

fun intervalLabel(m: Int): String = when {
    m == 0 -> "Tắt"
    m < 60 -> "$m phút"
    m < 1440 -> "${m / 60} giờ"
    else -> "${m / 1440} ngày"
}

data class WidgetSettings(
    val fontFamily: String = "sans-serif",
    val fontSize: Int = 18,
    val authorSize: Int = 13,
    val bold: Boolean = false,
    val italic: Boolean = false,
    val align: Align = Align.CENTER,
    val autoFit: Boolean = true,
    val showAuthor: Boolean = true,
    val showQuoteMarks: Boolean = true,
    val theme: WidgetTheme = WidgetTheme.AUTO,
    val bgOpacity: Int = 85,
    val cornerRadius: Int = 24,
    val padding: Int = 16,
    val intervalMinutes: Int = 60,
    val shuffle: Boolean = true,
)

data class AppState(
    val settings: WidgetSettings,
    val quotes: List<Quote>,
    val index: Int,
) {
    val current: Quote? get() = quotes.getOrNull(index.coerceIn(0, (quotes.size - 1).coerceAtLeast(0)))
}
