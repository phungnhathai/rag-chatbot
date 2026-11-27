package com.coverquotes.widget

import android.content.Context
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.glance.GlanceId
import androidx.glance.GlanceModifier
import androidx.glance.GlanceTheme
import androidx.glance.LocalSize
import androidx.glance.action.ActionParameters
import androidx.glance.action.clickable
import androidx.glance.appwidget.GlanceAppWidget
import androidx.glance.appwidget.GlanceAppWidgetReceiver
import androidx.glance.appwidget.SizeMode
import androidx.glance.appwidget.action.ActionCallback
import androidx.glance.appwidget.action.actionRunCallback
import androidx.glance.appwidget.cornerRadius
import androidx.glance.appwidget.provideContent
import androidx.glance.appwidget.updateAll
import androidx.glance.background
import androidx.glance.color.ColorProvider
import androidx.glance.layout.Alignment
import androidx.glance.layout.Column
import androidx.glance.layout.Spacer
import androidx.glance.layout.fillMaxSize
import androidx.glance.layout.fillMaxWidth
import androidx.glance.layout.height
import androidx.glance.layout.padding
import androidx.glance.text.FontFamily
import androidx.glance.text.FontStyle
import androidx.glance.text.FontWeight
import androidx.glance.text.Text
import androidx.glance.text.TextAlign
import androidx.glance.text.TextStyle
import androidx.glance.unit.ColorProvider
import com.coverquotes.data.Align
import com.coverquotes.data.AppState
import com.coverquotes.data.QuoteRepo
import com.coverquotes.data.WidgetSettings
import com.coverquotes.data.WidgetTheme
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlin.math.sqrt

class QuoteWidget : GlanceAppWidget() {
    // Exact: nhận kích thước thật của widget để tự co chữ trên màn hình ngoài hẹp của Fold.
    override val sizeMode = SizeMode.Exact

    override suspend fun provideGlance(context: Context, id: GlanceId) {
        val initial = QuoteRepo.snapshot(context)
        provideContent {
            val state by QuoteRepo.state(context).collectAsState(initial)
            GlanceTheme { QuoteContent(state) }
        }
    }
}

private data class Palette(val bg: ColorProvider, val text: ColorProvider, val sub: ColorProvider)

@Composable
private fun palette(s: WidgetSettings): Palette {
    val a = s.bgOpacity.coerceIn(0, 100) / 100f
    val light = Color(0xFFFFFFFF)
    val dark = Color(0xFF151517)
    val ink = Color(0xFF1B1B1F)
    val paper = Color(0xFFF3F3F6)
    return when (s.theme) {
        WidgetTheme.AUTO -> Palette(
            ColorProvider(day = light.copy(alpha = a), night = dark.copy(alpha = a)),
            ColorProvider(day = ink, night = paper),
            ColorProvider(day = ink.copy(alpha = 0.65f), night = paper.copy(alpha = 0.7f)),
        )
        WidgetTheme.LIGHT -> Palette(
            ColorProvider(light.copy(alpha = a)), ColorProvider(ink), ColorProvider(ink.copy(alpha = 0.65f)),
        )
        WidgetTheme.DARK -> Palette(
            ColorProvider(dark.copy(alpha = a)), ColorProvider(paper), ColorProvider(paper.copy(alpha = 0.7f)),
        )
        WidgetTheme.MATERIAL_YOU -> Palette(
            GlanceTheme.colors.widgetBackground, GlanceTheme.colors.onSurface, GlanceTheme.colors.primary,
        )
        WidgetTheme.CLEAR -> Palette(
            ColorProvider(Color.Black.copy(alpha = a * 0.35f)),
            ColorProvider(Color.White),
            ColorProvider(Color.White.copy(alpha = 0.8f)),
        )
    }
}

/** Ước lượng cỡ chữ lớn nhất để quote vừa khung (heuristic đơn giản). */
private fun fitSize(chars: Int, wDp: Float, hDp: Float, max: Int): Float {
    if (chars <= 0 || wDp <= 0f || hDp <= 0f) return max.toFloat()
    val s = sqrt(wDp * hDp / (0.62f * 1.4f * chars))
    return s.coerceIn(10f, max.toFloat())
}

@Composable
private fun QuoteContent(state: AppState) {
    val s = state.settings
    val q = state.current
    val p = palette(s)
    val size = LocalSize.current
    val pad = s.padding.toFloat()

    val body = when {
        q == null -> "Chưa có quote. Mở app để thêm."
        s.showQuoteMarks -> "“${q.text}”"
        else -> q.text
    }
    val showAuthor = s.showAuthor && !q?.author.isNullOrBlank()
    val reservedH = if (showAuthor) s.authorSize * 1.6f + 8f else 0f
    val bodySize = if (s.autoFit)
        fitSize(body.length, size.width.value - 2 * pad, size.height.value - 2 * pad - reservedH, s.fontSize)
    else s.fontSize.toFloat()

    val align = when (s.align) { Align.START -> TextAlign.Start; Align.CENTER -> TextAlign.Center; Align.END -> TextAlign.End }
    val hAlign = when (s.align) {
        Align.START -> Alignment.Horizontal.Start
        Align.CENTER -> Alignment.Horizontal.CenterHorizontally
        Align.END -> Alignment.Horizontal.End
    }
    val family = FontFamily(s.fontFamily)

    Column(
        modifier = GlanceModifier
            .fillMaxSize()
            .cornerRadius(s.cornerRadius.dp)
            .background(p.bg)
            .padding(s.padding.dp)
            .clickable(actionRunCallback<NextQuoteAction>()),
        verticalAlignment = Alignment.Vertical.CenterVertically,
        horizontalAlignment = hAlign,
    ) {
        Text(
            text = body,
            modifier = GlanceModifier.fillMaxWidth(),
            style = TextStyle(
                color = p.text,
                fontSize = bodySize.sp,
                fontFamily = family,
                fontWeight = if (s.bold) FontWeight.Bold else FontWeight.Normal,
                fontStyle = if (s.italic) FontStyle.Italic else FontStyle.Normal,
                textAlign = align,
            ),
        )
        if (showAuthor) {
            Spacer(GlanceModifier.height(8.dp))
            Text(
                text = "— ${q!!.author}",
                modifier = GlanceModifier.fillMaxWidth(),
                maxLines = 1,
                style = TextStyle(
                    color = p.sub,
                    fontSize = s.authorSize.sp,
                    fontFamily = family,
                    textAlign = align,
                ),
            )
        }
    }
}

/** Chạm vào widget để đổi quote. */
class NextQuoteAction : ActionCallback {
    override suspend fun onAction(context: Context, glanceId: GlanceId, parameters: ActionParameters) {
        QuoteRepo.next(context)
        QuoteWidget().updateAll(context)
    }
}

class QuoteWidgetReceiver : GlanceAppWidgetReceiver() {
    override val glanceAppWidget: GlanceAppWidget = QuoteWidget()

    override fun onEnabled(context: Context) {
        super.onEnabled(context)
        val pending = goAsync()
        CoroutineScope(Dispatchers.IO).launch {
            try {
                Scheduler.apply(context, QuoteRepo.snapshot(context).settings.intervalMinutes, replace = false)
            } finally {
                pending.finish()
            }
        }
    }
}
