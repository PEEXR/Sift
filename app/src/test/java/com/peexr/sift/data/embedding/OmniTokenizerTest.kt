package com.peexr.sift.data.embedding

import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assume
import org.junit.Test
import java.io.File

class OmniTokenizerTest {

    @Serializable
    private data class TokenizerFixture(
        val text: String,
        val ids_no_special: List<Int>,
        val ids_with_special: List<Int>
    )

    private val syntheticOmniTokenizerJson = """
    {
      "version": "1.0",
      "added_tokens": [
        { "id": 0, "content": "[PAD]", "normalized": false, "special": true },
        { "id": 1, "content": "[CLS]", "normalized": false, "special": true },
        { "id": 2, "content": "[SEP]", "normalized": false, "special": true },
        { "id": 3, "content": "[UNK]", "normalized": true, "special": true }
      ],
      "model": {
        "type": "Unigram",
        "unk_id": 3,
        "byte_fallback": false,
        "vocab": [
          ["[PAD]", 0.0],
          ["[CLS]", 0.0],
          ["[SEP]", 0.0],
          ["[UNK]", 0.0],
          ["▁", -5.0],
          ["▁hello", -1.0],
          ["▁world", -1.0],
          ["▁he", -3.0],
          ["llo", -3.0]
        ]
      }
    }
    """.trimIndent()

    @Test
    fun syntheticUnigramTokenizer_handlesAddedTokensNormalizerAndUnkFusion() {
        val tok = OmniTokenizer.load(syntheticOmniTokenizerJson.byteInputStream())

        assertEquals(1, tok.clsId)
        assertEquals(2, tok.sepId)
        assertEquals(3, tok.unkId)

        assertArrayEquals(intArrayOf(5, 6), tok.encode("  hello   world  ", addSpecial = false))
        assertArrayEquals(intArrayOf(1, 5, 6, 2), tok.encode("hello\nworld", addSpecial = true))
        assertArrayEquals(intArrayOf(1, 5, 2, 6, 2), tok.encode("hello [SEP] world", addSpecial = true))
        assertArrayEquals(intArrayOf(), tok.encode("   \n\t ", addSpecial = false))
        assertArrayEquals(intArrayOf(1, 2), tok.encode("", addSpecial = true))

        // Consecutive unknown chars 'x' and 'y' fuse into a single [UNK] (3)
        assertArrayEquals(intArrayOf(4, 3), tok.encode("xy", addSpecial = false))
    }

    @Test
    fun realOmniTokenizer_matchesAllReferenceFixturesExactly() {
        val tokenizerFile = resolveRealTokenizerFile()
        Assume.assumeNotNull(
            "tools/finetune/score_local/models/tokenizer.json not found; skipping OmniTokenizer fixture test",
            tokenizerFile
        )
        Assume.assumeTrue(
            "Tokenizer file missing or empty",
            tokenizerFile != null && tokenizerFile.isFile && tokenizerFile.length() > 0
        )

        val stream = javaClass.classLoader?.getResourceAsStream("omni_tokenizer_fixtures.json")
            ?: error("Missing test resource omni_tokenizer_fixtures.json")
        val fixturesJson = stream.bufferedReader(Charsets.UTF_8).use { it.readText() }
        val fixtures = Json.decodeFromString<List<TokenizerFixture>>(fixturesJson)

        val tokenizer = OmniTokenizer.load(tokenizerFile!!)

        for (fx in fixtures) {
            val actualNoSpecial = tokenizer.encode(fx.text, addSpecial = false)
            assertArrayEquals(
                "ids_no_special mismatch for ${fx.text.replace("\n", "\\n")}",
                fx.ids_no_special.toIntArray(),
                actualNoSpecial
            )

            val actualWithSpecial = tokenizer.encode(fx.text, addSpecial = true)
            assertArrayEquals(
                "ids_with_special mismatch for ${fx.text.replace("\n", "\\n")}",
                fx.ids_with_special.toIntArray(),
                actualWithSpecial
            )
        }
    }

    private fun resolveRealTokenizerFile(): File? {
        val relPath = "tools/finetune/score_local/models/tokenizer.json"
        var dir: File? = File(System.getProperty("user.dir") ?: ".").absoluteFile
        repeat(5) {
            val cur = dir ?: return@repeat
            val candidate = File(cur, relPath)
            if (candidate.isFile && candidate.length() > 0L) {
                return candidate
            }
            dir = cur.parentFile
        }
        return null
    }
}
