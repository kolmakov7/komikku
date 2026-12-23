package eu.kanade.tachiyomi.ui.reader.viewer

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.Typeface
import android.view.View
import eu.kanade.domain.ai.TranslatedRegion
import kotlin.math.max
import kotlin.math.min

// KMK -->
/**
 * Draws translated regions over the page image. Coordinates are 0..1000
 * relative to the source image; [imageRect] is the image rect in view
 * coordinates (from the underlying SubsamplingScaleImageView transform),
 * so boxes follow zoom/pan.
 */
class TranslationOverlayView(context: Context) : View(context) {
    private var regions: List<TranslatedRegion> = emptyList()
    private var imageRect = RectF()

    init {
        setWillNotDraw(false)
    }

    private val bgPaint = Paint().apply {
        color = Color.argb(210, 0, 0, 0)
        style = Paint.Style.FILL
    }
    private val textPaint = Paint().apply {
        color = Color.WHITE
        typeface = Typeface.DEFAULT_BOLD
        textAlign = Paint.Align.CENTER
        isAntiAlias = true
    }

    fun setRegions(regions: List<TranslatedRegion>, imageRect: RectF) {
        this.regions = regions
        this.imageRect = imageRect
        invalidate()
    }

    fun clear() {
        regions = emptyList()
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        if (regions.isEmpty() || imageRect.isEmpty) return
        val w = imageRect.width()
        val h = imageRect.height()
        for (region in regions) {
            if (region.bbox.size != 4) continue
            val rect = RectF(
                imageRect.left + w * region.bbox[0] / 1000f,
                imageRect.top + h * region.bbox[1] / 1000f,
                imageRect.left + w * region.bbox[2] / 1000f,
                imageRect.top + h * region.bbox[3] / 1000f,
            )
            val lines = region.translatedText.lines().filter { it.isNotBlank() }
            if (lines.isEmpty()) continue
            val textHeight = max(24f, min(72f, rect.height() * 0.45f))
            textPaint.textSize = textHeight
            val lineHeight = textPaint.fontMetrics.run { descent - ascent + leading }
            val total = lineHeight * lines.size
            // Keep the box at least as tall as the translated text.
            val drawRect = RectF(rect.left, rect.top, rect.right, rect.top + max(rect.height(), total + 12f))
            canvas.drawRoundRect(drawRect, 8f, 8f, bgPaint)
            var y = drawRect.top + (drawRect.height() - total) / 2f - textPaint.fontMetrics.ascent
            for (line in lines) {
                canvas.drawText(line, drawRect.centerX(), y, textPaint)
                y += lineHeight
            }
        }
    }
}
// KMK <--
