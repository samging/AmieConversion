package modelrt.convert

import java.nio.charset.StandardCharsets
import java.nio.file.DirectoryNotEmptyException
import java.nio.file.FileAlreadyExistsException
import java.nio.file.Files
import java.nio.file.Path
import java.nio.file.StandardCopyOption
import java.nio.file.StandardOpenOption
import java.security.MessageDigest
import java.util.concurrent.ConcurrentHashMap
import kotlin.io.path.isRegularFile
import kotlin.io.path.name

/**
 * Content-addressed store of conversion results. An entry is a directory named by a key that covers the source
 * file's content, the conversion options, and the converter's sources and requirements, so a changed model,
 * option or converter makes a new entry and nothing stale is reused.
 *
 * Entries are built in a temporary directory and renamed into place, so concurrent callers, in this process or
 * others, never see a half-written entry. Hashing a large model is slow, so content hashes are also kept in
 * `index.tsv`, keyed by real path, size and modification time.
 */
public class ConversionCache(public val directory: Path) {
    private val locks = ConcurrentHashMap<String, Any>()
    private val indexLock = Any()
    private val index: Path = directory.resolve("index.tsv")

    /** The entry for [key], built by [build] into an empty directory on a miss. Returns it and whether it was a hit. */
    public fun entry(key: String, build: (Path) -> Unit): Pair<Path, Boolean> {
        val target = directory.resolve(key)
        if (Files.isDirectory(target)) return target to true
        synchronized(locks.computeIfAbsent(key) { Any() }) {
            if (Files.isDirectory(target)) return target to true
            Files.createDirectories(directory)
            val staging = Files.createTempDirectory(directory, "$key.tmp-")
            try {
                build(staging)
                try {
                    Files.move(staging, target, StandardCopyOption.ATOMIC_MOVE)
                } catch (_: FileAlreadyExistsException) {
                    return target to true // another process built it first
                } catch (_: DirectoryNotEmptyException) {
                    return target to true
                }
                return target to false
            } finally {
                deleteRecursively(staging)
            }
        }
    }

    /**
     * Why the conversion of [key] failed when it was last tried, null when it didn't. A failure is kept until the
     * model, the options or a converter change (they make another key) or it is [forgetFailure]d.
     */
    public fun failure(key: String): String? = failureFile(key).takeIf { Files.isRegularFile(it) }?.let { Files.readString(it) }

    public fun recordFailure(key: String, reason: String) {
        Files.createDirectories(failureFile(key).parent)
        Files.writeString(failureFile(key), reason)
    }

    public fun forgetFailure(key: String): Boolean = Files.deleteIfExists(failureFile(key))

    private fun failureFile(key: String): Path = directory.resolve("failures").resolve("$key.txt")

    /** The text kept in [key]'s entry as [name], made by [build] on a miss (a digest, a small answer of Python). */
    public fun text(key: String, name: String, build: () -> String): String {
        val (dir, _) = entry(key) { staging -> Files.writeString(staging.resolve(name), build()) }
        return Files.readString(dir.resolve(name))
    }

    /** SHA-256 of [file], plus its `<name>.data` companion (ONNX external data) when there is one. */
    public fun contentHash(file: Path): String {
        val companion = file.resolveSibling("${file.name}.data").takeIf { it.isRegularFile() }
        val fingerprint = buildList {
            add(file.toRealPath().toString())
            for (f in listOfNotNull(file, companion)) {
                add(Files.size(f).toString())
                add(Files.getLastModifiedTime(f).toMillis().toString())
            }
        }.joinToString("|")
        lookup(fingerprint)?.let { return it }

        val digest = MessageDigest.getInstance("SHA-256")
        update(digest, file)
        if (companion != null) {
            digest.update("external_data".toByteArray())
            update(digest, companion)
        }
        val hash = hex(digest.digest())
        synchronized(indexLock) {
            Files.createDirectories(directory)
            Files.writeString(index, "$fingerprint\t$hash\n", StandardCharsets.UTF_8, StandardOpenOption.CREATE, StandardOpenOption.APPEND)
        }
        return hash
    }

    /** SHA-256 of a converter's Python sources and requirements.txt, skipping its venv and tests. */
    public fun sourcesHash(converter: Path): String {
        val digest = MessageDigest.getInstance("SHA-256")
        Files.walk(converter, 4).use { paths ->
            paths.filter { it.isRegularFile() && (it.name.endsWith(".py") || it.name == "requirements.txt") }
                .filter { p -> converter.relativize(p).none { it.name in SKIPPED_DIRS } }
                .map { converter.relativize(it).toString() to it }
                .sorted(compareBy { it.first })
                .forEach { (relative, path) ->
                    digest.update(relative.toByteArray())
                    digest.update(0)
                    update(digest, path)
                }
        }
        return hex(digest.digest())
    }

    private fun lookup(fingerprint: String): String? {
        if (!Files.isRegularFile(index)) return null
        // The last entry wins, so a rewritten file overrides older ones.
        return Files.readAllLines(index).lastOrNull { it.substringBeforeLast('\t') == fingerprint }?.substringAfterLast('\t')
    }

    public companion object {
        private val SKIPPED_DIRS = setOf(".venv", "venv", "env", "tests", "__pycache__", ".git")

        public fun default(): ConversionCache = ConversionCache(
            System.getenv("MODELRT_CACHE_DIR")?.let(Path::of) ?: Path.of(System.getProperty("user.home"), ".cache", "modelrt"),
        )

        public fun key(vararg parts: String): String {
            val digest = MessageDigest.getInstance("SHA-256")
            parts.forEach { digest.update(it.toByteArray(StandardCharsets.UTF_8)); digest.update(0) }
            return hex(digest.digest())
        }

        private fun update(digest: MessageDigest, file: Path) {
            Files.newInputStream(file).use { input ->
                val buffer = ByteArray(1 shl 20)
                while (true) {
                    val read = input.read(buffer)
                    if (read <= 0) break
                    digest.update(buffer, 0, read)
                }
            }
        }

        private fun hex(bytes: ByteArray) = bytes.joinToString("") { "%02x".format(it) }

        private fun deleteRecursively(path: Path) {
            if (!Files.exists(path)) return
            Files.walk(path).use { paths -> paths.sorted(Comparator.reverseOrder()).forEach(Files::deleteIfExists) }
        }
    }
}
