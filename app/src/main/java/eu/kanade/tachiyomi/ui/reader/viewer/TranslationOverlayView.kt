package eu.kanade.tachiyomi.ui.reader.viewer

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.Typeface
import android.view.View
import com.davemorrissey.labs.subscaleview.SubsamplingScaleImageView
import eu.kanade.domain.ai.TranslatedRegion
import kotlin.math.max
import kotlin.math.min

// KMK -->
/**
 * Draws translated regions over the page image. Coordinates are 0..1000
 * relative to the source image. The image rect is resolved from the current
 * [SubsamplingScaleImageView] state on every draw so it stays correct after
 * layout changes, recycling and zoom/pan without depending on refresh timing.
 */
class TranslationOverlayView(
    context: Context,
    private val imageViewProvider: () -> SubsamplingScaleImageView?,
) : View(context) {
    private var regions: List<TranslatedRegion> = emptyList()

    private val density = resources.displayMetrics.density
    private val bgPaint = Paint().apply {
        color = Color.WHITE
        style = Paint.Style.FILL
    }
    private val textPaint = Paint().apply {
        color = Color.BLACK
        typeface = Typeface.DEFAULT_BOLD
        textAlign = Paint.Align.CENTER
        isAntiAlias = true
    }

    init {
        setWillNotDraw(false)
    }

    fun setRegions(regions: List<TranslatedRegion>) {
        this.regions = regions
        invalidate()
    }

    fun clear() {
        regions = emptyList()
        invalidate()
    }

    private fun imageRect(): RectF? {
        val view = imageViewProvider() ?: return null
        if (!view.isReady || view.width <= 0 || view.height <= 0) return null
        val topLeft = view.sourceToViewCoord(0f, 0f) ?: return null
        val bottomRight = view.sourceToViewCoord(view.sWidth.toFloat(), view.sHeight.toFloat()) ?: return null
        if (bottomRight.x <= topLeft.x || bottomRight.y <= topLeft.y) return null
        return RectF(topLeft.x, topLeft.y, bottomRight.x, bottomRight.y)
    }

    override fun onDraw(canvas: Canvas) {
        if (regions.isEmpty()) return
        val imageRect = imageRect() ?: return
        val w = imageRect.width()
        val h = imageRect.height()
        for (region in regions) {
            if (region.bbox.size != 4) continue
            val box = RectF(
                imageRect.left + w * region.bbox[0] / 1000f,
                imageRect.top + h * region.bbox[1] / 1000f,
                imageRect.left + w * region.bbox[2] / 1000f,
                imageRect.top + h * region.bbox[3] / 1000f,
            )
            drawTranslatedRegion(canvas, region.translatedText, box)
        }
    }

    private fun drawTranslatedRegion(canvas: Canvas, text: String, box: RectF) {
        if (text.isBlank() || box.width() <= 2f || box.height() <= 1f) return
        val padX = max(4f * density, box.width() * 0.04f)
        val padY = max(3f * density, box.height() * 0.06f)
        val bgBox = RectF(box.left - padX, box.top - padY, box.right + padX, box.bottom + padY)
        val maxWidth = (bgBox.width() * 0.96f).coerceAtLeast(24f * density)
        val minFont = 6f * density
        val maxFont = max(11f * density, min(bgBox.height() * 1.2f, 100f * density))
        val allowedHeight = bgBox.height() * 1.15f

        fun layoutFor(size: Float): Triple<List<String>, Float, Boolean> {
            textPaint.textSize = size
            val wrapped = wrap(text, textPaint, maxWidth)
            return Triple(wrapped.lines, lineSpacing() * wrapped.lines.size, wrapped.brokeWord)
        }

        var low = minFont
        var high = maxFont
        var chosenSize = minFont
        var chosenLines = emptyList<String>()
        while (high - low > 0.5f) {
            val mid = (low + high) / 2f
            val (lines, height, brokeWord) = layoutFor(mid)
            if (height <= allowedHeight && !brokeWord) {
                chosenSize = mid
                chosenLines = lines
                low = mid
            } else {
                high = mid
            }
        }
        if (chosenLines.isEmpty()) {
            val (lines, _, _) = layoutFor(minFont)
            chosenSize = minFont
            chosenLines = lines
        }

        textPaint.textSize = chosenSize
        val lineHeight = lineSpacing()
        val totalHeight = lineHeight * chosenLines.size
        val bgHeight = max(bgBox.height(), totalHeight + 2f * density)
        val drawBox = RectF(bgBox.left, bgBox.top, bgBox.right, bgBox.top + bgHeight)
        canvas.drawRoundRect(drawBox, 5f * density, 5f * density, bgPaint)

        val metrics = textPaint.fontMetrics
        var y = drawBox.top + (drawBox.height() - totalHeight) / 2f - metrics.ascent
        for (line in chosenLines) {
            canvas.drawText(line, drawBox.centerX(), y, textPaint)
            y += lineHeight
        }
    }

    private fun lineSpacing(): Float = with(textPaint) {
        fontMetrics.run { descent - ascent + leading }
    }.coerceAtLeast(textPaint.textSize * 1.1f)

    private data class WrapResult(val lines: List<String>, val brokeWord: Boolean)

    private fun wrap(text: String, paint: Paint, maxWidth: Float): WrapResult {
        val result = mutableListOf<String>()
        var brokeWord = false
        for (paragraph in text.replace("\r", "").split("\n")) {
            val words = paragraph.trim().split(Regex("\\s+")).filter { it.isNotEmpty() }
            if (words.isEmpty()) continue
            var line = ""
            for (word in words) {
                val candidate = if (line.isEmpty()) word else "$line $word"
                if (paint.measureText(candidate) <= maxWidth) {
                    line = candidate
                } else {
                    if (line.isNotEmpty()) result.add(line)
                    if (paint.measureText(word) <= maxWidth) {
                        line = word
                    } else {
                        brokeWord = true
                        var chunk = ""
                        for (ch in word) {
                            val next = chunk + ch
                            if (chunk.isNotEmpty() && paint.measureText(next) > maxWidth) {
                                result.add(chunk)
                                chunk = ch.toString()
                            } else {
                                chunk = next
                            }
                        }
                        line = chunk
                    }
                }
            }
            if (line.isNotEmpty()) result.add(line)
        }
        return WrapResult(result, brokeWord)
    }
}
// KMK <--
