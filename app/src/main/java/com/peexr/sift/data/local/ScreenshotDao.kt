package com.peexr.sift.data.local

import androidx.room.Dao
import androidx.room.Insert
import androidx.room.OnConflictStrategy
import androidx.room.Query
import androidx.room.Transaction
import kotlinx.coroutines.flow.Flow

import androidx.room.SkipQueryVerification

@Dao
interface ScreenshotDao {

    @Query("SELECT * FROM screenshots ORDER BY dateAdded DESC")
    fun getAllScreenshotsFlow(): Flow<List<ScreenshotEntity>>

    @Query("SELECT id, uri, displayName, dateAdded, sizeBytes FROM screenshots ORDER BY dateAdded DESC")
    fun getLibraryRowsFlow(): Flow<List<LibraryRow>>

    @Query("SELECT COUNT(*) FROM screenshots WHERE isProcessed = 0 OR embedding IS NULL")
    fun countNeedingIndexingFlow(): Flow<Int>

    @Query("SELECT COUNT(*) FROM screenshots")
    fun countAllFlow(): Flow<Int>

    @Query("SELECT * FROM screenshots WHERE id = :id")
    suspend fun getScreenshotById(id: Long): ScreenshotEntity?

    @Insert(onConflict = OnConflictStrategy.IGNORE)
    suspend fun insertNewScreenshots(screenshots: List<ScreenshotEntity>)

    @Query("SELECT id FROM screenshots")
    suspend fun getAllScreenshotIds(): List<Long>

    @Query("UPDATE screenshots SET embedding = :embedding WHERE id = :id")
    suspend fun updateEmbedding(id: Long, embedding: ByteArray)

    @Query("SELECT id, embedding FROM screenshots WHERE embedding IS NOT NULL")
    suspend fun getAllEmbeddings(): List<EmbeddingRow>

    @Query("SELECT id, dateAdded, embedding FROM screenshots WHERE embedding IS NOT NULL ORDER BY dateAdded ASC")
    suspend fun getEmbeddedRefs(): List<EmbeddedRow>

    @Query("SELECT id, ocrText FROM screenshots WHERE ocrText != ''")
    suspend fun getOcrTexts(): List<OcrRow>

    @Query("SELECT id, uri FROM screenshots WHERE embedding IS NULL")
    suspend fun getScreenshotsNeedingEmbedding(): List<ScreenshotUriRow>

    @Query("""
        SELECT id, uri, isProcessed, (embedding IS NULL) AS needsEmbedding, ocrText
        FROM screenshots
        WHERE isProcessed = 0 OR embedding IS NULL
        ORDER BY (id IN (SELECT screenshotId FROM screenshot_collections WHERE source = 'MANUAL')) DESC, dateAdded DESC
    """)
    suspend fun getScreenshotsNeedingIndexing(): List<IndexingRow>

    @Query("""
        SELECT id, uri, isProcessed, (embedding IS NULL) AS needsEmbedding, ocrText
        FROM screenshots
        WHERE embedding IS NULL
          AND id IN (SELECT screenshotId FROM screenshot_collections WHERE source = 'MANUAL')
        ORDER BY dateAdded DESC
    """)
    suspend fun getManualScreenshotsNeedingEmbedding(): List<IndexingRow>

    @Query("SELECT * FROM screenshots WHERE id IN (:ids)")
    suspend fun getScreenshotsByIds(ids: List<Long>): List<ScreenshotEntity>

    @SkipQueryVerification
    @Query("SELECT rowid FROM screenshots_fts WHERE screenshots_fts MATCH :query ORDER BY rank LIMIT :limit")
    suspend fun searchOcrIds(query: String, limit: Int = 100): List<Long>

    @Query("UPDATE screenshots SET ocrText = :ocrText, visualLabels = :visualLabels, isProcessed = 1 WHERE id = :id")
    suspend fun updatePerception(id: Long, ocrText: String, visualLabels: String)

    @Query("UPDATE screenshots SET isJunk = :isJunk, junkConfidence = :confidence, junkRationale = :rationale WHERE id = :id")
    suspend fun updateJunkStatus(id: Long, isJunk: Boolean, confidence: Double, rationale: String)

    @Query("DELETE FROM screenshots WHERE id IN (:ids)")
    suspend fun deleteScreenshots(ids: List<Long>)

    // Collections
    @Query("SELECT * FROM collections ORDER BY name ASC")
    fun getAllCollectionsFlow(): Flow<List<CollectionEntity>>

    @Query("""
        SELECT
            c.id,
            c.name,
            c.description,
            c.colorHex,
            c.autoFill,
            (SELECT COUNT(*) FROM screenshot_collections sc WHERE sc.collectionId = c.id AND sc.source != 'EXCLUDED') AS memberCount,
            (SELECT COUNT(*) FROM screenshot_collections sc WHERE sc.collectionId = c.id AND sc.source = 'AUTO') AS reviewCount,
            COALESCE((
                SELECT SUM(s.sizeBytes)
                FROM screenshot_collections sc
                INNER JOIN screenshots s ON s.id = sc.screenshotId
                WHERE sc.collectionId = c.id AND sc.source != 'EXCLUDED'
            ), 0) AS totalBytes
        FROM collections c
        ORDER BY c.name ASC
    """)
    fun getCollectionSummariesFlow(): Flow<List<CollectionSummaryRow>>

    @Query("""
        SELECT collectionId, uri FROM (
            SELECT 
                sc.collectionId AS collectionId, 
                s.uri AS uri,
                ROW_NUMBER() OVER (
                    PARTITION BY sc.collectionId 
                    ORDER BY (CASE WHEN sc.source = 'MANUAL' THEN 0 ELSE 1 END) ASC, s.dateAdded DESC
                ) AS rn
            FROM screenshot_collections sc
            INNER JOIN screenshots s ON s.id = sc.screenshotId
            WHERE sc.source != 'EXCLUDED'
        ) WHERE rn <= 3
    """)
    fun getCollectionPreviewsFlow(): Flow<List<CollectionPreviewRow>>

    @Insert(onConflict = OnConflictStrategy.REPLACE)
    suspend fun insertCollection(collection: CollectionEntity)

    @Query("UPDATE collections SET description = :description WHERE id = :id")
    suspend fun updateCollectionDescription(id: String, description: String)

    @Query("DELETE FROM collections WHERE id = :id")
    suspend fun deleteCollection(id: String)

    @Query("SELECT * FROM collections WHERE autoFill = 1")
    suspend fun getAutoFillCollections(): List<CollectionEntity>

    @Query("SELECT * FROM collections WHERE id = :id")
    suspend fun getCollectionById(id: String): CollectionEntity?

    // Cross reference
    @Insert(onConflict = OnConflictStrategy.IGNORE)
    suspend fun assignToCollection(crossRef: ScreenshotCollectionCrossRef)

    @Query("DELETE FROM screenshot_collections WHERE screenshotId = :screenshotId AND collectionId = :collectionId")
    suspend fun removeFromCollection(screenshotId: Long, collectionId: String)

    @Query("DELETE FROM screenshot_collections WHERE collectionId = :collectionId AND source = 'AUTO'")
    suspend fun clearAutoMembers(collectionId: String)

    @Insert(onConflict = OnConflictStrategy.IGNORE)
    suspend fun insertMemberships(rows: List<ScreenshotCollectionCrossRef>)

    @Transaction
    suspend fun replaceAutoMembers(collectionId: String, rows: List<ScreenshotCollectionCrossRef>) {
        clearAutoMembers(collectionId)
        insertMemberships(rows)
    }

    @Insert(onConflict = OnConflictStrategy.REPLACE)
    suspend fun upsertMembership(row: ScreenshotCollectionCrossRef)

    @Query("SELECT s.id AS id, s.embedding AS embedding FROM screenshots s INNER JOIN screenshot_collections sc ON sc.screenshotId = s.id WHERE sc.collectionId = :collectionId AND sc.source = :source AND s.embedding IS NOT NULL")
    suspend fun getFeedbackEmbeddings(collectionId: String, source: String): List<EmbeddingRow>

    @Query("""
        SELECT sc.screenshotId AS screenshotId, c.name AS name
        FROM screenshot_collections sc
        INNER JOIN collections c ON c.id = sc.collectionId
        WHERE sc.source != 'EXCLUDED'
    """)
    fun getAllMembershipNamesFlow(): Flow<List<MembershipNameRow>>

    @Query("""
        SELECT sc.screenshotId AS screenshotId, c.name AS name
        FROM screenshot_collections sc
        INNER JOIN collections c ON c.id = sc.collectionId
        WHERE sc.source != 'EXCLUDED' AND sc.screenshotId IN (:ids)
    """)
    suspend fun getMembershipNamesForScreenshots(ids: List<Long>): List<MembershipNameRow>

    @Query("""
        SELECT c.* FROM collections c
        INNER JOIN screenshot_collections sc ON c.id = sc.collectionId
        WHERE sc.screenshotId = :screenshotId AND sc.source != 'EXCLUDED'
    """)
    suspend fun getCollectionsForScreenshot(screenshotId: Long): List<CollectionEntity>

    @Query("""
        SELECT s.* FROM screenshots s
        INNER JOIN screenshot_collections sc ON s.id = sc.screenshotId
        WHERE sc.collectionId = :collectionId AND sc.source != 'EXCLUDED'
        ORDER BY s.dateAdded DESC
    """)
    fun getScreenshotsForCollectionFlow(collectionId: String): Flow<List<ScreenshotEntity>>

    @Query("""
        SELECT s.id, s.uri, s.displayName, s.dateAdded, s.sizeBytes, sc.source
        FROM screenshots s
        INNER JOIN screenshot_collections sc ON s.id = sc.screenshotId
        WHERE sc.collectionId = :collectionId AND sc.source != 'EXCLUDED'
        ORDER BY s.dateAdded DESC
    """)
    fun getCollectionMembersFlow(collectionId: String): Flow<List<CollectionMemberItemRow>>

    @Query("""
        SELECT s.*, sc.source AS membershipSource, sc.score AS membershipScore
        FROM screenshots s
        INNER JOIN screenshot_collections sc ON s.id = sc.screenshotId
        WHERE sc.collectionId = :collectionId AND sc.source != 'EXCLUDED'
        ORDER BY (sc.score IS NULL), sc.score ASC, s.dateAdded DESC
    """)
    suspend fun getReviewQueue(collectionId: String): List<CollectionMemberRow>

    @Query("SELECT * FROM screenshots WHERE isJunk = 1 ORDER BY dateAdded DESC")
    fun getJunkScreenshotsFlow(): Flow<List<ScreenshotEntity>>

    @Query("SELECT COUNT(*) FROM screenshots WHERE isJunk = 1")
    fun getJunkCountFlow(): Flow<Int>

    @Query("SELECT SUM(sizeBytes) FROM screenshots WHERE isJunk = 1")
    fun getRecoverableBytesFlow(): Flow<Long?>

    @Query("SELECT id, uri, displayName, dateAdded, sizeBytes, ocrText, isProcessed, (embedding IS NOT NULL) AS hasEmbedding FROM screenshots WHERE id = :id")
    fun getScreenshotDetailFlow(id: Long): Flow<ScreenshotDetailRow?>

    @Query("SELECT collectionId, source FROM screenshot_collections WHERE screenshotId = :id")
    fun getMembershipsForScreenshotFlow(id: Long): Flow<List<MembershipRow>>

    // Backup & Restore
    @Query("SELECT * FROM collections ORDER BY name ASC")
    suspend fun getAllCollections(): List<CollectionEntity>

    @Query("""
        SELECT sc.collectionId, s.displayName, s.dateAdded, s.sizeBytes
        FROM screenshot_collections sc
        INNER JOIN screenshots s ON s.id = sc.screenshotId
        WHERE sc.source = 'MANUAL'
    """)
    suspend fun getManualBackupMemberships(): List<BackupMembershipRow>

    @Query("""
        SELECT sc.collectionId, s.displayName, s.dateAdded, s.sizeBytes
        FROM screenshot_collections sc
        INNER JOIN screenshots s ON s.id = sc.screenshotId
        WHERE sc.source = 'EXCLUDED'
    """)
    suspend fun getExcludedBackupMemberships(): List<BackupMembershipRow>

    @Query("SELECT id, displayName, dateAdded, sizeBytes FROM screenshots")
    suspend fun getAllCandidatesForBackup(): List<CandidateScreenshotRow>

    // Re-indexing
    @Query("UPDATE screenshots SET embedding = NULL")
    suspend fun clearAllEmbeddings()

    @Query("UPDATE screenshots SET isProcessed = 0, ocrText = '', visualLabels = '', embedding = NULL")
    suspend fun resetAllScreenshotsForReindexing()

    @Query("DELETE FROM screenshot_collections WHERE source = 'AUTO'")
    suspend fun clearAllAutoMemberships()

    // Library stats
    @Query("SELECT COUNT(*) FROM screenshots")
    suspend fun countAll(): Int

    @Query("SELECT COUNT(*) FROM screenshots WHERE isProcessed = 1 AND embedding IS NOT NULL")
    suspend fun countIndexed(): Int

    // Full Backup & Restore
    @Query("SELECT id, displayName, dateAdded, sizeBytes, ocrText, visualLabels, isProcessed, embedding FROM screenshots")
    suspend fun getAllForBackup(): List<BackupScreenshotRow>

    @Query("SELECT screenshotId, collectionId, source, score FROM screenshot_collections")
    suspend fun getAllMemberships(): List<BackupFullMembershipRow>

    @Query("SELECT id, displayName, dateAdded, sizeBytes, isProcessed, (embedding IS NOT NULL) AS hasEmbedding FROM screenshots")
    suspend fun getAllCandidatesForRestore(): List<RestoreCandidateRow>

    @Query("UPDATE screenshots SET ocrText = :ocrText, visualLabels = :visualLabels, isProcessed = :isProcessed, embedding = :embedding WHERE id = :id")
    suspend fun updateRestoredScreenshot(
        id: Long,
        ocrText: String,
        visualLabels: String,
        isProcessed: Boolean,
        embedding: ByteArray?
    )

    // Collection classifier queries
    @Query("""
        SELECT DISTINCT s.id AS id, s.embedding AS embedding
        FROM screenshots s
        INNER JOIN screenshot_collections sc ON sc.screenshotId = s.id
        WHERE sc.collectionId != :excludeCollectionId AND sc.source = 'MANUAL' AND s.embedding IS NOT NULL
    """)
    suspend fun getOtherManualEmbeddings(excludeCollectionId: String): List<EmbeddingRow>

    @Query("SELECT * FROM screenshots WHERE displayName IN (:names)")
    suspend fun getScreenshotsByDisplayNames(names: List<String>): List<ScreenshotEntity>

    @Query("SELECT COUNT(*) FROM screenshots WHERE embedding IS NOT NULL")
    suspend fun countWithEmbedding(): Int

    @Query("SELECT screenshotId FROM screenshot_collections WHERE collectionId = :collectionId")
    suspend fun getMemberScreenshotIds(collectionId: String): List<Long>
}
