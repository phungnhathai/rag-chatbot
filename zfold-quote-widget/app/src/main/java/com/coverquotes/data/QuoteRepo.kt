package com.coverquotes.data

import android.content.Context
import androidx.datastore.preferences.core.MutablePreferences
import androidx.datastore.preferences.core.Preferences
import androidx.datastore.preferences.core.booleanPreferencesKey
import androidx.datastore.preferences.core.edit
import androidx.datastore.preferences.core.intPreferencesKey
import androidx.datastore.preferences.core.stringPreferencesKey
import androidx.datastore.preferences.preferencesDataStore
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.map
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import kotlin.random.Random

private val Context.dataStore by preferencesDataStore("cover_quotes")

object QuoteRepo {
    private val json = Json { ignoreUnknownKeys = true }

    private val QUOTES = stringPreferencesKey("quotes")
    private val INDEX = intPreferencesKey("index")
    private val FONT = stringPreferencesKey("font")
    private val FONT_SIZE = intPreferencesKey("font_size")
    private val AUTHOR_SIZE = intPreferencesKey("author_size")
    private val BOLD = booleanPreferencesKey("bold")
    private val ITALIC = booleanPreferencesKey("italic")
    private val ALIGN = stringPreferencesKey("align")
    private val AUTO_FIT = booleanPreferencesKey("auto_fit")
    private val SHOW_AUTHOR = booleanPreferencesKey("show_author")
    private val SHOW_MARKS = booleanPreferencesKey("show_marks")
    private val THEME = stringPreferencesKey("theme")
    private val BG_OPACITY = intPreferencesKey("bg_opacity")
    private val CORNER = intPreferencesKey("corner")
    private val PADDING = intPreferencesKey("padding")
    private val INTERVAL = intPreferencesKey("interval")
    private val SHUFFLE = booleanPreferencesKey("shuffle")

    fun state(ctx: Context): Flow<AppState> = ctx.dataStore.data.map { it.toState() }

    suspend fun snapshot(ctx: Context): AppState = state(ctx).first()

    private fun Preferences.quotes(): List<Quote> =
        this[QUOTES]?.let { runCatching { json.decodeFromString<List<Quote>>(it) }.getOrNull() }
            ?: DEFAULT_QUOTES

    private fun MutablePreferences.putQuotes(list: List<Quote>) {
        this[QUOTES] = json.encodeToString(list)
    }

    private fun Preferences.toState(): AppState {
        val d = WidgetSettings()
        val s = WidgetSettings(
            fontFamily = this[FONT] ?: d.fontFamily,
            fontSize = this[FONT_SIZE] ?: d.fontSize,
            authorSize = this[AUTHOR_SIZE] ?: d.authorSize,
            bold = this[BOLD] ?: d.bold,
            italic = this[ITALIC] ?: d.italic,
            align = this[ALIGN]?.let { runCatching { Align.valueOf(it) }.getOrNull() } ?: d.align,
            autoFit = this[AUTO_FIT] ?: d.autoFit,
            showAuthor = this[SHOW_AUTHOR] ?: d.showAuthor,
            showQuoteMarks = this[SHOW_MARKS] ?: d.showQuoteMarks,
            theme = this[THEME]?.let { runCatching { WidgetTheme.valueOf(it) }.getOrNull() } ?: d.theme,
            bgOpacity = this[BG_OPACITY] ?: d.bgOpacity,
            cornerRadius = this[CORNER] ?: d.cornerRadius,
            padding = this[PADDING] ?: d.padding,
            intervalMinutes = this[INTERVAL] ?: d.intervalMinutes,
            shuffle = this[SHUFFLE] ?: d.shuffle,
        )
        return AppState(s, quotes(), this[INDEX] ?: 0)
    }

    suspend fun saveSettings(ctx: Context, s: WidgetSettings) {
        ctx.dataStore.edit {
            it[FONT] = s.fontFamily
            it[FONT_SIZE] = s.fontSize
            it[AUTHOR_SIZE] = s.authorSize
            it[BOLD] = s.bold
            it[ITALIC] = s.italic
            it[ALIGN] = s.align.name
            it[AUTO_FIT] = s.autoFit
            it[SHOW_AUTHOR] = s.showAuthor
            it[SHOW_MARKS] = s.showQuoteMarks
            it[THEME] = s.theme.name
            it[BG_OPACITY] = s.bgOpacity
            it[CORNER] = s.cornerRadius
            it[PADDING] = s.padding
            it[INTERVAL] = s.intervalMinutes
            it[SHUFFLE] = s.shuffle
        }
    }

    /** Chuyển sang quote kế tiếp (ngẫu nhiên hoặc tuần tự). */
    suspend fun next(ctx: Context) {
        ctx.dataStore.edit { p ->
            val size = p.quotes().size
            if (size <= 1) { p[INDEX] = 0; return@edit }
            val cur = (p[INDEX] ?: 0).coerceIn(0, size - 1)
            val shuffle = p[SHUFFLE] ?: WidgetSettings().shuffle
            p[INDEX] = if (shuffle) {
                var n: Int
                do { n = Random.nextInt(size) } while (n == cur)
                n
            } else (cur + 1) % size
        }
    }

    suspend fun show(ctx: Context, id: Long) {
        ctx.dataStore.edit { p ->
            val i = p.quotes().indexOfFirst { it.id == id }
            if (i >= 0) p[INDEX] = i
        }
    }

    private fun newId() = System.currentTimeMillis() * 1000 + Random.nextInt(1000)

    suspend fun add(ctx: Context, items: List<Pair<String, String>>) {
        val clean = items.map { it.first.trim() to it.second.trim() }.filter { it.first.isNotEmpty() }
        if (clean.isEmpty()) return
        ctx.dataStore.edit { p ->
            p.putQuotes(p.quotes() + clean.mapIndexed { i, (t, a) -> Quote(newId() + i, t, a) })
        }
    }

    suspend fun update(ctx: Context, q: Quote) {
        ctx.dataStore.edit { p ->
            p.putQuotes(p.quotes().map { if (it.id == q.id) q.copy(text = q.text.trim(), author = q.author.trim()) else it })
        }
    }

    suspend fun delete(ctx: Context, id: Long) {
        ctx.dataStore.edit { p ->
            val list = p.quotes()
            val i = list.indexOfFirst { it.id == id }
            if (i < 0) return@edit
            val cur = p[INDEX] ?: 0
            val newList = list.filterNot { it.id == id }
            p.putQuotes(newList)
            p[INDEX] = when {
                newList.isEmpty() -> 0
                i < cur -> cur - 1
                else -> cur.coerceAtMost(newList.size - 1)
            }
        }
    }

    /**
     * Thêm nhiều quote, mỗi dòng một quote. Tác giả đặt sau dấu " - ", " — " hoặc "|".
     * Ví dụ:  Biết đủ là đủ — Lão Tử
     */
    fun parseBulk(text: String): List<Pair<String, String>> =
        text.lines().map { it.trim() }.filter { it.isNotEmpty() }.map { line ->
            val sep = listOf("|", " — ", " – ", " - ").firstOrNull { line.contains(it) }
            if (sep == null) line to ""
            else line.substringBeforeLast(sep).trim().trim('"', '“', '”') to line.substringAfterLast(sep).trim()
        }
}
