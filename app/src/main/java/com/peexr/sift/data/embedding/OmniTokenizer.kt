package com.peexr.sift.data.embedding

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.BufferedReader
import java.io.EOFException
import java.io.File
import java.io.InputStream
import java.io.InputStreamReader
import java.io.Reader
import java.text.Normalizer
import java.util.regex.Pattern

/**
 * Unigram tokenizer for OmniDeBERTa-300M (Hugging Face `tokenizers` JSON format).
 *
 * Pipeline matching tokenizer.json:
 * 1. Atomic matching of unnormalized added/special tokens (`normalized = false`).
 * 2. Normalizer: Replace `\s{2,}|[\n\r\t]` -> `" "`, NFC normalization, Strip right.
 * 3. Atomic matching of normalized added/special tokens (`normalized = true`, e.g. `[UNK]`).
 * 4. Pre-tokenizer: Metaspace (`▁`, `prepend_scheme = always`, `split = true`).
 * 5. Unigram Viterbi segmentation maximizing log-probability, fusing consecutive unknown chars.
 * 6. Post-processor (when `addSpecial = true`): `[CLS]` (1) ... `[SEP]` (2).
 */
class OmniTokenizer(
    val vocabMap: Map<String, Int>,
    val logProbs: DoubleArray,
    val unnormalizedAddedTokens: Map<String, Int>,
    val normalizedAddedTokens: Map<String, Int>,
    val clsId: Int = CLS_ID,
    val sepId: Int = SEP_ID,
    val unkId: Int = UNK_ID
) {
    private val maxLenByFirstChar: IntArray = IntArray(65536).also { table ->
        for (piece in vocabMap.keys) {
            if (piece.isNotEmpty()) {
                val idx = piece[0].code
                if (piece.length > table[idx]) {
                    table[idx] = piece.length
                }
            }
        }
    }

    private val unkScore: Double = run {
        var minLp = 0.0
        for (lp in logProbs) {
            if (lp < minLp) minLp = lp
        }
        minLp - UNK_PENALTY
    }

    private val unnormalizedRegex: Regex? = buildAddedTokenRegex(unnormalizedAddedTokens)
    private val normalizedRegex: Regex? = buildAddedTokenRegex(normalizedAddedTokens)

    fun encode(text: String, addSpecial: Boolean = true): IntArray {
        if (text.isEmpty()) {
            return if (addSpecial) intArrayOf(clsId, sepId) else intArrayOf()
        }

        val tokenIds = ArrayList<Int>()
        splitAndProcess(text, unnormalizedRegex, unnormalizedAddedTokens, tokenIds) { slice ->
            val normalized = normalize(slice)
            if (normalized.isNotEmpty()) {
                splitAndProcess(normalized, normalizedRegex, normalizedAddedTokens, tokenIds) { subSlice ->
                    preTokenizeAndEncode(subSlice, tokenIds)
                }
            }
        }

        if (!addSpecial) {
            return tokenIds.toIntArray()
        }

        val result = IntArray(tokenIds.size + 2)
        result[0] = clsId
        for (i in tokenIds.indices) {
            result[i + 1] = tokenIds[i]
        }
        result[result.size - 1] = sepId
        return result
    }

    private inline fun splitAndProcess(
        text: String,
        regex: Regex?,
        addedMap: Map<String, Int>,
        outIds: ArrayList<Int>,
        onPlainSlice: (String) -> Unit
    ) {
        if (regex == null) {
            onPlainSlice(text)
            return
        }
        var lastIndex = 0
        for (match in regex.findAll(text)) {
            if (match.range.first > lastIndex) {
                onPlainSlice(text.substring(lastIndex, match.range.first))
            }
            val id = addedMap[match.value] ?: unkId
            outIds.add(id)
            lastIndex = match.range.last + 1
        }
        if (lastIndex < text.length) {
            onPlainSlice(text.substring(lastIndex))
        }
    }

    private fun normalize(text: String): String {
        val collapsed = NORMALIZER_COLLAPSE_PATTERN.matcher(text).replaceAll(" ")
        val nfc = if (Normalizer.isNormalized(collapsed, Normalizer.Form.NFC)) {
            collapsed
        } else {
            Normalizer.normalize(collapsed, Normalizer.Form.NFC)
        }
        return nfc.trimEnd()
    }

    private fun preTokenizeAndEncode(text: String, outIds: ArrayList<Int>) {
        if (text.isEmpty()) return
        val replaced = text.replace(' ', METASPACE)
        val prefixed = if (replaced[0] != METASPACE) {
            "$METASPACE$replaced"
        } else {
            replaced
        }

        // Metaspace split=true, MergedWithNext: every '▁' begins a new chunk.
        var start = 0
        val len = prefixed.length
        while (start < len) {
            var next = prefixed.indexOf(METASPACE, start + 1)
            if (next == -1) next = len
            encodeUnigramChunk(prefixed, start, next, outIds)
            start = next
        }
    }

    private fun encodeUnigramChunk(
        text: String,
        start: Int,
        end: Int,
        outIds: ArrayList<Int>
    ) {
        if (start >= end) return

        // Build Unicode code point boundary offsets relative to `text`.
        val maxCp = end - start
        val cpOffsets = IntArray(maxCp + 1)
        var cpCount = 0
        var idx = start
        while (idx < end) {
            cpOffsets[cpCount++] = idx
            idx += Character.charCount(text.codePointAt(idx))
        }
        cpOffsets[cpCount] = end

        val bestScore = DoubleArray(cpCount + 1) { Double.NEGATIVE_INFINITY }
        val prevIndex = IntArray(cpCount + 1) { -1 }
        val bestTokenId = IntArray(cpCount + 1) { unkId }
        val isUnkEdge = BooleanArray(cpCount + 1) { false }
        bestScore[0] = 0.0

        for (i in 0 until cpCount) {
            val baseScore = bestScore[i]
            if (baseScore == Double.NEGATIVE_INFINITY) continue

            val startChar = cpOffsets[i]
            val maxLen = maxLenByFirstChar[text[startChar].code]
            var hasSingleNode = false

            if (maxLen > 0) {
                for (j in (i + 1)..cpCount) {
                    val endChar = cpOffsets[j]
                    if (endChar - startChar > maxLen) break
                    val piece = text.substring(startChar, endChar)
                    val id = vocabMap[piece]
                    if (id != null) {
                        if (j == i + 1) hasSingleNode = true
                        val candidateScore = baseScore + logProbs[id]
                        if (candidateScore > bestScore[j]) {
                            bestScore[j] = candidateScore
                            prevIndex[j] = i
                            bestTokenId[j] = id
                            isUnkEdge[j] = false
                        }
                    }
                }
            }

            if (!hasSingleNode) {
                val j = i + 1
                val candidateScore = baseScore + unkScore
                if (candidateScore > bestScore[j]) {
                    bestScore[j] = candidateScore
                    prevIndex[j] = i
                    bestTokenId[j] = unkId
                    isUnkEdge[j] = true
                }
            }
        }

        // Backtrack best segmentation
        val revIds = IntArray(cpCount)
        val revUnk = BooleanArray(cpCount)
        var count = 0
        var pos = cpCount
        while (pos > 0) {
            val prev = prevIndex[pos]
            if (prev < 0) break
            revIds[count] = bestTokenId[pos]
            revUnk[count] = isUnkEdge[pos]
            count++
            pos = prev
        }

        // Emit in forward order, fusing consecutive unknown edges into a single UNK token.
        var prevWasUnk = false
        for (k in count - 1 downTo 0) {
            val isUnk = revUnk[k]
            if (isUnk && prevWasUnk) {
                continue
            }
            outIds.add(revIds[k])
            prevWasUnk = isUnk
        }
    }

    companion object {
        const val QUERY_PREFIX = "task: search result | query: "
        const val PAD_ID = 0
        const val CLS_ID = 1
        const val SEP_ID = 2
        const val UNK_ID = 3
        private const val METASPACE = '\u2581'
        private const val UNK_PENALTY = 10.0

        private const val UNICODE_WS =
            "[\\t\\n\\u000B\\f\\r \\u0085\\u00A0\\u1680\\u2000-\\u200A\\u2028\\u2029\\u202F\\u205F\\u3000]"

        private val NORMALIZER_COLLAPSE_PATTERN: Pattern = Pattern.compile(
            "$UNICODE_WS{2,}|[\\n\\r\\t]"
        )

        private fun buildAddedTokenRegex(tokens: Map<String, Int>): Regex? {
            if (tokens.isEmpty()) return null
            val pattern = tokens.keys
                .sortedByDescending { it.length }
                .joinToString("|") { Regex.escape(it) }
            return Regex(pattern)
        }

        @Volatile
        private var instance: OmniTokenizer? = null

        suspend fun getInstance(file: File): OmniTokenizer = withContext(Dispatchers.IO) {
            instance ?: synchronized(this) {
                instance ?: load(file).also { instance = it }
            }
        }

        fun load(file: File): OmniTokenizer {
            return file.inputStream().buffered().use { load(it) }
        }

        fun load(inputStream: InputStream): OmniTokenizer {
            val reader = BufferedReader(InputStreamReader(inputStream.buffered(), Charsets.UTF_8))
            return StreamingOmniTokenizerParser(reader).parse()
        }

        fun resetInstance() {
            instance = null
        }
    }
}

internal class StreamingOmniTokenizerParser(private val reader: Reader) {
    private val buffer = CharArray(8192)
    private var bufPos = 0
    private var bufLimit = 0
    private var peekedChar: Int = -1

    private fun nextChar(): Int {
        if (peekedChar != -1) {
            val c = peekedChar
            peekedChar = -1
            return c
        }
        if (bufPos >= bufLimit) {
            bufLimit = reader.read(buffer)
            bufPos = 0
            if (bufLimit <= 0) return -1
        }
        return buffer[bufPos++].code
    }

    private fun unreadChar(c: Int) {
        peekedChar = c
    }

    private fun peekChar(): Int {
        if (peekedChar != -1) return peekedChar
        val c = nextChar()
        peekedChar = c
        return c
    }

    private fun skipWhitespace(): Int {
        while (true) {
            val c = nextChar()
            if (c == -1) return -1
            if (c != ' '.code && c != '\t'.code && c != '\n'.code && c != '\r'.code) {
                return c
            }
        }
    }

    private fun hexVal(c: Int): Int = when (c.toChar()) {
        in '0'..'9' -> c - '0'.code
        in 'a'..'f' -> c - 'a'.code + 10
        in 'A'..'F' -> c - 'A'.code + 10
        else -> 0
    }

    private fun readString(): String {
        val c = skipWhitespace()
        if (c != '"'.code) {
            throw IllegalStateException("Expected '\"' but got '${if (c != -1) c.toChar() else "EOF"}' ($c)")
        }
        val sb = StringBuilder()
        while (true) {
            val ch = nextChar()
            if (ch == -1) throw EOFException("Unexpected EOF inside string")
            if (ch == '"'.code) break
            if (ch == '\\'.code) {
                when (val esc = nextChar()) {
                    '"'.code -> sb.append('"')
                    '\\'.code -> sb.append('\\')
                    '/'.code -> sb.append('/')
                    'b'.code -> sb.append('\b')
                    'f'.code -> sb.append('\u000C')
                    'n'.code -> sb.append('\n')
                    'r'.code -> sb.append('\r')
                    't'.code -> sb.append('\t')
                    'u'.code -> {
                        val h1 = nextChar()
                        val h2 = nextChar()
                        val h3 = nextChar()
                        val h4 = nextChar()
                        val cp = (hexVal(h1) shl 12) or (hexVal(h2) shl 8) or (hexVal(h3) shl 4) or hexVal(h4)
                        sb.append(cp.toChar())
                    }
                    else -> sb.append(esc.toChar())
                }
            } else {
                sb.append(ch.toChar())
            }
        }
        return sb.toString()
    }

    private fun readInt(): Int {
        val c = skipWhitespace()
        val sb = StringBuilder()
        sb.append(c.toChar())
        while (true) {
            val peek = peekChar()
            if ((peek in '0'.code..'9'.code) || peek == '-'.code) {
                sb.append(nextChar().toChar())
            } else {
                break
            }
        }
        return sb.toString().toInt()
    }

    private fun readDouble(): Double {
        val c = skipWhitespace()
        val sb = StringBuilder()
        sb.append(c.toChar())
        while (true) {
            val peek = peekChar()
            if ((peek in '0'.code..'9'.code) ||
                peek == '-'.code ||
                peek == '+'.code ||
                peek == '.'.code ||
                peek == 'e'.code ||
                peek == 'E'.code
            ) {
                sb.append(nextChar().toChar())
            } else {
                break
            }
        }
        return sb.toString().toDouble()
    }

    private fun readBoolean(): Boolean {
        val c = skipWhitespace()
        unreadChar(c)
        val sb = StringBuilder()
        while (true) {
            val peek = peekChar()
            if (peek in 'a'.code..'z'.code || peek in 'A'.code..'Z'.code) {
                sb.append(nextChar().toChar())
            } else {
                break
            }
        }
        return sb.toString().equals("true", ignoreCase = true)
    }

    private fun readColon() {
        val c = skipWhitespace()
        if (c != ':'.code) {
            throw IllegalStateException("Expected ':' but got '${if (c != -1) c.toChar() else "EOF"}'")
        }
    }

    private fun readComma() {
        val c = skipWhitespace()
        if (c != ','.code) {
            throw IllegalStateException("Expected ',' but got '${if (c != -1) c.toChar() else "EOF"}'")
        }
    }

    private fun skipToArrayEnd() {
        val c = skipWhitespace()
        if (c != ']'.code) {
            throw IllegalStateException("Expected ']' but got '${if (c != -1) c.toChar() else "EOF"}'")
        }
    }

    private fun hasNextObjectEntry(): Boolean {
        val c = skipWhitespace()
        if (c == '}'.code) return false
        if (c == ','.code) {
            val next = skipWhitespace()
            if (next == '}'.code) return false
            unreadChar(next)
            return true
        }
        unreadChar(c)
        return true
    }

    private fun hasNextArrayEntry(): Boolean {
        val c = skipWhitespace()
        if (c == ']'.code) return false
        if (c == ','.code) {
            val next = skipWhitespace()
            if (next == ']'.code) return false
            unreadChar(next)
            return true
        }
        unreadChar(c)
        return true
    }

    private fun skipValue() {
        when (skipWhitespace()) {
            '{'.code -> skipObject()
            '['.code -> skipArray()
            '"'.code -> skipStringBody()
            else -> skipLiteral()
        }
    }

    private fun skipObject() {
        var depth = 1
        while (depth > 0) {
            val c = nextChar()
            if (c == -1) break
            when (c) {
                '"'.code -> skipStringBody()
                '{'.code -> depth++
                '}'.code -> depth--
            }
        }
    }

    private fun skipArray() {
        var depth = 1
        while (depth > 0) {
            val c = nextChar()
            if (c == -1) break
            when (c) {
                '"'.code -> skipStringBody()
                '['.code -> depth++
                ']'.code -> depth--
            }
        }
    }

    private fun skipStringBody() {
        while (true) {
            val c = nextChar()
            if (c == -1 || c == '"'.code) break
            if (c == '\\'.code) nextChar()
        }
    }

    private fun skipLiteral() {
        while (true) {
            val c = peekChar()
            if (c == -1 || c == ','.code || c == '}'.code || c == ']'.code ||
                c == ' '.code || c == '\t'.code || c == '\n'.code || c == '\r'.code
            ) {
                break
            }
            nextChar()
        }
    }

    fun parse(): OmniTokenizer {
        val vocabMap = HashMap<String, Int>(131072)
        val logProbsList = ArrayList<Double>(131072)
        val unnormalizedAddedTokens = HashMap<String, Int>()
        val normalizedAddedTokens = HashMap<String, Int>()
        var unkId = OmniTokenizer.UNK_ID

        val rootOpen = skipWhitespace()
        if (rootOpen != '{'.code) {
            throw IllegalStateException("Expected '{' at root of tokenizer.json")
        }

        while (hasNextObjectEntry()) {
            val key = readString()
            readColon()
            when (key) {
                "added_tokens" -> {
                    val arrOpen = skipWhitespace()
                    if (arrOpen == '['.code) {
                        while (hasNextArrayEntry()) {
                            val objOpen = skipWhitespace()
                            if (objOpen == '{'.code) {
                                var id = -1
                                var content: String? = null
                                var normalized = false
                                while (hasNextObjectEntry()) {
                                    val fName = readString()
                                    readColon()
                                    when (fName) {
                                        "id" -> id = readInt()
                                        "content" -> content = readString()
                                        "normalized" -> normalized = readBoolean()
                                        else -> skipValue()
                                    }
                                }
                                if (id != -1 && content != null) {
                                    if (normalized) {
                                        normalizedAddedTokens[content] = id
                                    } else {
                                        unnormalizedAddedTokens[content] = id
                                    }
                                }
                            } else {
                                unreadChar(objOpen)
                                skipValue()
                            }
                        }
                    } else {
                        unreadChar(arrOpen)
                        skipValue()
                    }
                }
                "model" -> {
                    val mOpen = skipWhitespace()
                    if (mOpen == '{'.code) {
                        while (hasNextObjectEntry()) {
                            val mKey = readString()
                            readColon()
                            when (mKey) {
                                "unk_id" -> unkId = readInt()
                                "vocab" -> {
                                    val vOpen = skipWhitespace()
                                    if (vOpen == '['.code) {
                                        var idx = 0
                                        while (hasNextArrayEntry()) {
                                            val entryStart = skipWhitespace()
                                            if (entryStart == '['.code) {
                                                val piece = readString()
                                                readComma()
                                                val score = readDouble()
                                                skipToArrayEnd()
                                                vocabMap[piece] = idx
                                                logProbsList.add(score)
                                                idx++
                                            } else {
                                                unreadChar(entryStart)
                                                skipValue()
                                            }
                                        }
                                    } else {
                                        unreadChar(vOpen)
                                        skipValue()
                                    }
                                }
                                else -> skipValue()
                            }
                        }
                    } else {
                        unreadChar(mOpen)
                        skipValue()
                    }
                }
                else -> skipValue()
            }
        }

        val clsId = unnormalizedAddedTokens["[CLS]"]
            ?: vocabMap["[CLS]"]
            ?: OmniTokenizer.CLS_ID
        val sepId = unnormalizedAddedTokens["[SEP]"]
            ?: vocabMap["[SEP]"]
            ?: OmniTokenizer.SEP_ID

        val logProbs = DoubleArray(logProbsList.size) { logProbsList[it] }

        return OmniTokenizer(
            vocabMap = vocabMap,
            logProbs = logProbs,
            unnormalizedAddedTokens = unnormalizedAddedTokens,
            normalizedAddedTokens = normalizedAddedTokens,
            clsId = clsId,
            sepId = sepId,
            unkId = unkId
        )
    }
}
