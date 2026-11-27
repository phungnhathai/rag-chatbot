package com.coverquotes.ui

import android.content.Context
import android.graphics.Typeface
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.List
import androidx.compose.material.icons.filled.Add
import androidx.compose.material.icons.filled.DateRange
import androidx.compose.material.icons.filled.Delete
import androidx.compose.material.icons.filled.Edit
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material.icons.filled.Star
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.FilterChip
import androidx.compose.material3.FloatingActionButton
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Slider
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.glance.appwidget.updateAll
import com.coverquotes.data.Align
import com.coverquotes.data.AppState
import com.coverquotes.data.INTERVAL_OPTIONS
import com.coverquotes.data.Quote
import com.coverquotes.data.QuoteRepo
import com.coverquotes.data.SYSTEM_FONTS
import com.coverquotes.data.WidgetSettings
import com.coverquotes.data.WidgetTheme
import com.coverquotes.data.intervalLabel
import com.coverquotes.widget.QuoteWidget
import com.coverquotes.widget.Scheduler
import kotlinx.coroutines.launch
import kotlin.math.roundToInt

private suspend fun refresh(ctx: Context) = QuoteWidget().updateAll(ctx)

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun AppScreen() {
    val ctx = LocalContext.current
    val state by remember { QuoteRepo.state(ctx) }.collectAsState(initial = null)
    var tab by rememberSaveable { mutableIntStateOf(0) }
    val tabs = listOf("Quote", "Giao diện", "Lịch đổi")

    Scaffold(
        topBar = { TopAppBar(title = { Text("Cover Quotes") }) },
        bottomBar = {
            NavigationBar {
                NavigationBarItem(tab == 0, { tab = 0 }, { Icon(Icons.AutoMirrored.Filled.List, null) }, label = { Text(tabs[0]) })
                NavigationBarItem(tab == 1, { tab = 1 }, { Icon(Icons.Filled.Star, null) }, label = { Text(tabs[1]) })
                NavigationBarItem(tab == 2, { tab = 2 }, { Icon(Icons.Filled.DateRange, null) }, label = { Text(tabs[2]) })
            }
        },
    ) { pad ->
        val s = state ?: return@Scaffold
        Box(Modifier.padding(pad).fillMaxSize()) {
            when (tab) {
                0 -> QuotesTab(s)
                1 -> AppearanceTab(s)
                else -> ScheduleTab(s)
            }
        }
    }
}

// ---------------- Quotes ----------------

@Composable
private fun QuotesTab(state: AppState) {
    val ctx = LocalContext.current
    val scope = rememberCoroutineScope()
    var editing by remember { mutableStateOf<Quote?>(null) }
    var adding by remember { mutableStateOf(false) }
    var bulk by remember { mutableStateOf(false) }
    val currentId = state.current?.id

    Box(Modifier.fillMaxSize()) {
        LazyColumn(contentPadding = PaddingValues(16.dp, 8.dp, 16.dp, 96.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            item {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Text("${state.quotes.size} quote · chạm để hiện lên widget", style = MaterialTheme.typography.bodyMedium, modifier = Modifier.weight(1f))
                    TextButton(onClick = { bulk = true }) { Text("Thêm nhiều") }
                }
            }
            items(state.quotes, key = { it.id }) { q ->
                val isCurrent = q.id == currentId
                Card(
                    colors = CardDefaults.cardColors(
                        containerColor = if (isCurrent) MaterialTheme.colorScheme.primaryContainer else MaterialTheme.colorScheme.surfaceContainer,
                    ),
                    modifier = Modifier.fillMaxWidth().clickable {
                        scope.launch { QuoteRepo.show(ctx, q.id); refresh(ctx) }
                    },
                ) {
                    Row(Modifier.padding(start = 16.dp, top = 12.dp, bottom = 12.dp), verticalAlignment = Alignment.CenterVertically) {
                        Column(Modifier.weight(1f)) {
                            if (isCurrent) Text("Đang hiển thị", style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.primary)
                            Text(q.text, maxLines = 3, overflow = TextOverflow.Ellipsis)
                            if (q.author.isNotBlank()) Text("— ${q.author}", style = MaterialTheme.typography.bodySmall)
                        }
                        IconButton(onClick = { editing = q }) { Icon(Icons.Filled.Edit, "Sửa") }
                        IconButton(onClick = { scope.launch { QuoteRepo.delete(ctx, q.id); refresh(ctx) } }) {
                            Icon(Icons.Filled.Delete, "Xoá")
                        }
                    }
                }
            }
        }
        FloatingActionButton(onClick = { adding = true }, modifier = Modifier.align(Alignment.BottomEnd).padding(16.dp)) {
            Icon(Icons.Filled.Add, "Thêm quote")
        }
    }

    if (adding || editing != null) {
        QuoteDialog(
            initial = editing,
            onDismiss = { adding = false; editing = null },
            onSave = { text, author ->
                val e = editing
                scope.launch {
                    if (e == null) QuoteRepo.add(ctx, listOf(text to author)) else QuoteRepo.update(ctx, e.copy(text = text, author = author))
                    refresh(ctx)
                }
                adding = false; editing = null
            },
        )
    }
    if (bulk) {
        BulkDialog(onDismiss = { bulk = false }, onSave = { raw ->
            scope.launch { QuoteRepo.add(ctx, QuoteRepo.parseBulk(raw)); refresh(ctx) }
            bulk = false
        })
    }
}

@Composable
private fun QuoteDialog(initial: Quote?, onDismiss: () -> Unit, onSave: (String, String) -> Unit) {
    var text by remember { mutableStateOf(initial?.text ?: "") }
    var author by remember { mutableStateOf(initial?.author ?: "") }
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text(if (initial == null) "Thêm quote" else "Sửa quote") },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                OutlinedTextField(text, { text = it }, label = { Text("Nội dung") }, minLines = 3, modifier = Modifier.fillMaxWidth())
                OutlinedTextField(author, { author = it }, label = { Text("Tác giả (không bắt buộc)") }, singleLine = true, modifier = Modifier.fillMaxWidth())
            }
        },
        confirmButton = { TextButton(onClick = { onSave(text, author) }, enabled = text.isNotBlank()) { Text("Lưu") } },
        dismissButton = { TextButton(onClick = onDismiss) { Text("Huỷ") } },
    )
}

@Composable
private fun BulkDialog(onDismiss: () -> Unit, onSave: (String) -> Unit) {
    var raw by remember { mutableStateOf("") }
    val count = QuoteRepo.parseBulk(raw).size
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("Thêm nhiều quote") },
        text = {
            Column {
                Text("Mỗi dòng một quote. Tác giả đặt sau dấu \" - \" hoặc \"|\".", style = MaterialTheme.typography.bodySmall)
                Spacer(Modifier.height(8.dp))
                OutlinedTextField(
                    raw, { raw = it },
                    placeholder = { Text("Biết đủ là đủ - Lão Tử\nSống chậm lại | Khuyết danh") },
                    minLines = 6, modifier = Modifier.fillMaxWidth().heightIn(max = 320.dp),
                )
            }
        },
        confirmButton = { TextButton(onClick = { onSave(raw) }, enabled = count > 0) { Text("Thêm $count") } },
        dismissButton = { TextButton(onClick = onDismiss) { Text("Huỷ") } },
    )
}

// ---------------- Appearance ----------------

private fun previewFamily(name: String, bold: Boolean, italic: Boolean): FontFamily {
    val style = when {
        bold && italic -> Typeface.BOLD_ITALIC
        bold -> Typeface.BOLD
        italic -> Typeface.ITALIC
        else -> Typeface.NORMAL
    }
    return FontFamily(Typeface.create(name, style))
}

@Composable
private fun WidgetPreview(state: AppState) {
    val s = state.settings
    val q = state.current
    val dark = androidx.compose.foundation.isSystemInDarkTheme()
    val a = s.bgOpacity / 100f
    val (bg, fg) = when (s.theme) {
        WidgetTheme.AUTO -> if (dark) Color(0xFF151517).copy(alpha = a) to Color(0xFFF3F3F6) else Color.White.copy(alpha = a) to Color(0xFF1B1B1F)
        WidgetTheme.LIGHT -> Color.White.copy(alpha = a) to Color(0xFF1B1B1F)
        WidgetTheme.DARK -> Color(0xFF151517).copy(alpha = a) to Color(0xFFF3F3F6)
        WidgetTheme.MATERIAL_YOU -> MaterialTheme.colorScheme.secondaryContainer to MaterialTheme.colorScheme.onSurface
        WidgetTheme.CLEAR -> Color.Black.copy(alpha = a * 0.35f) to Color.White
    }
    val align = when (s.align) { Align.START -> TextAlign.Start; Align.CENTER -> TextAlign.Center; Align.END -> TextAlign.End }
    val family = previewFamily(s.fontFamily, s.bold, s.italic)
    val body = q?.text?.let { if (s.showQuoteMarks) "“$it”" else it } ?: "Chưa có quote"

    // Nền mô phỏng hình nền điện thoại để thấy độ trong suốt.
    Box(
        Modifier.fillMaxWidth().clip(RoundedCornerShape(20.dp))
            .background(androidx.compose.ui.graphics.Brush.linearGradient(listOf(Color(0xFF3A6EA5), Color(0xFFB65C7A))))
            .padding(20.dp),
    ) {
        Column(
            Modifier.fillMaxWidth().clip(RoundedCornerShape(s.cornerRadius.dp)).background(bg).padding(s.padding.dp),
        ) {
            Text(
                body, color = fg, fontSize = s.fontSize.sp, fontFamily = family, textAlign = align,
                fontWeight = if (s.bold) FontWeight.Bold else FontWeight.Normal,
                fontStyle = if (s.italic) FontStyle.Italic else FontStyle.Normal,
                modifier = Modifier.fillMaxWidth(),
            )
            if (s.showAuthor && !q?.author.isNullOrBlank()) {
                Spacer(Modifier.height(8.dp))
                Text("— ${q!!.author}", color = fg.copy(alpha = 0.7f), fontSize = s.authorSize.sp,
                    fontFamily = previewFamily(s.fontFamily, false, false), textAlign = align, modifier = Modifier.fillMaxWidth())
            }
        }
    }
}

@Composable
private fun Section(title: String) {
    Spacer(Modifier.height(16.dp))
    Text(title, style = MaterialTheme.typography.titleSmall, color = MaterialTheme.colorScheme.primary)
    Spacer(Modifier.height(8.dp))
}

@Composable
private fun SwitchRow(label: String, checked: Boolean, onChange: (Boolean) -> Unit) {
    Row(Modifier.fillMaxWidth().clickable { onChange(!checked) }.padding(vertical = 4.dp), verticalAlignment = Alignment.CenterVertically) {
        Text(label, Modifier.weight(1f))
        Switch(checked, onChange)
    }
}

@Composable
private fun SliderRow(label: String, value: Int, range: IntRange, suffix: String = "", onChange: (Int) -> Unit) {
    Column {
        Row { Text(label, Modifier.weight(1f)); Text("$value$suffix", style = MaterialTheme.typography.labelLarge) }
        Slider(
            value = value.toFloat(),
            onValueChange = { onChange(it.roundToInt()) },
            valueRange = range.first.toFloat()..range.last.toFloat(),
        )
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun AppearanceTab(state: AppState) {
    val ctx = LocalContext.current
    val scope = rememberCoroutineScope()
    val s = state.settings
    fun set(n: WidgetSettings) = scope.launch { QuoteRepo.saveSettings(ctx, n); refresh(ctx) }

    Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(16.dp)) {
        WidgetPreview(state)
        Text("Xem trước. Trên widget thật, chữ có thể tự co cho vừa khung.", style = MaterialTheme.typography.bodySmall, modifier = Modifier.padding(top = 6.dp))

        Section("Font hệ thống")
        FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            SYSTEM_FONTS.forEach { f ->
                FilterChip(
                    selected = s.fontFamily == f.family,
                    onClick = { set(s.copy(fontFamily = f.family)) },
                    label = { Text(f.label, fontFamily = previewFamily(f.family, false, false)) },
                )
            }
        }

        Section("Chữ")
        SliderRow("Cỡ chữ quote", s.fontSize, 10..40, "sp") { set(s.copy(fontSize = it)) }
        SliderRow("Cỡ chữ tác giả", s.authorSize, 8..24, "sp") { set(s.copy(authorSize = it)) }
        SwitchRow("Tự co chữ cho vừa widget", s.autoFit) { set(s.copy(autoFit = it)) }
        SwitchRow("In đậm", s.bold) { set(s.copy(bold = it)) }
        SwitchRow("In nghiêng", s.italic) { set(s.copy(italic = it)) }
        SwitchRow("Hiện dấu ngoặc kép", s.showQuoteMarks) { set(s.copy(showQuoteMarks = it)) }
        SwitchRow("Hiện tác giả", s.showAuthor) { set(s.copy(showAuthor = it)) }
        Text("Căn lề")
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Align.entries.forEach { a -> FilterChip(s.align == a, { set(s.copy(align = a)) }, { Text(a.label) }) }
        }

        Section("Nền")
        FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            WidgetTheme.entries.forEach { t -> FilterChip(s.theme == t, { set(s.copy(theme = t)) }, { Text(t.label) }) }
        }
        if (s.theme != WidgetTheme.MATERIAL_YOU) {
            SliderRow("Độ đậm nền", s.bgOpacity, 0..100, "%") { set(s.copy(bgOpacity = it)) }
        }
        SliderRow("Bo góc", s.cornerRadius, 0..40, "dp") { set(s.copy(cornerRadius = it)) }
        SliderRow("Khoảng đệm", s.padding, 4..32, "dp") { set(s.copy(padding = it)) }

        Spacer(Modifier.height(16.dp))
        HorizontalDivider()
        TextButton(onClick = { set(WidgetSettings(intervalMinutes = s.intervalMinutes, shuffle = s.shuffle)) }) {
            Text("Khôi phục giao diện mặc định")
        }
    }
}

// ---------------- Schedule ----------------

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun ScheduleTab(state: AppState) {
    val ctx = LocalContext.current
    val scope = rememberCoroutineScope()
    val s = state.settings

    Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(16.dp)) {
        Section("Tự đổi quote sau mỗi")
        FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            INTERVAL_OPTIONS.forEach { m ->
                FilterChip(
                    selected = s.intervalMinutes == m,
                    onClick = {
                        scope.launch {
                            QuoteRepo.saveSettings(ctx, s.copy(intervalMinutes = m))
                            Scheduler.apply(ctx, m)
                        }
                    },
                    label = { Text(intervalLabel(m)) },
                )
            }
        }
        Text(
            "Android giới hạn tối thiểu 15 phút, và có thể trễ một chút khi máy ở chế độ tiết kiệm pin. " +
                "Nếu thấy không đổi, vào Cài đặt › Ứng dụng › Cover Quotes › Pin › chọn \"Không hạn chế\".",
            style = MaterialTheme.typography.bodySmall,
        )

        Section("Thứ tự")
        SwitchRow("Ngẫu nhiên (tắt = lần lượt theo danh sách)", s.shuffle) {
            scope.launch { QuoteRepo.saveSettings(ctx, s.copy(shuffle = it)) }
        }

        Spacer(Modifier.height(16.dp))
        FilledTonalButton(onClick = { scope.launch { QuoteRepo.next(ctx); refresh(ctx) } }) {
            Icon(Icons.Filled.Refresh, null)
            Spacer(Modifier.width(8.dp))
            Text("Đổi quote ngay")
        }
        Spacer(Modifier.height(8.dp))
        Text("Mẹo: chạm vào widget cũng đổi sang quote khác.", style = MaterialTheme.typography.bodySmall)
    }
}
