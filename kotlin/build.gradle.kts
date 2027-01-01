import org.jetbrains.kotlin.gradle.dsl.JvmTarget

// A library, not an application: other JVM projects depend on it and call ModelPipeline, ExecuTorchRuntime,
// Converters and ConversionCache. `./gradlew publishToMavenLocal` installs it as modelrt:modelrt:<version>.
plugins {
    kotlin("jvm") version "2.3.0"
    `java-library`
    `maven-publish`
}

group = "modelrt"
version = "0.3.9"

repositories { mavenCentral() }

dependencies {
    // The reference conversions are checked against: ONNX models on ONNX Runtime
    implementation("com.microsoft.onnxruntime:onnxruntime:1.31.1")
    testImplementation(kotlin("test"))
}

// The Foreign Function & Memory API (java.lang.foreign) is final from Java 22.
java {
    sourceCompatibility = JavaVersion.VERSION_22
    targetCompatibility = JavaVersion.VERSION_22
    withSourcesJar()
}
kotlin {
    compilerOptions { jvmTarget.set(JvmTarget.JVM_22) }
    // Every public declaration states its visibility, so the published API is only what is meant to be.
    explicitApi()
}

// The runtime library calls native code; allow it without the JVM's warning.
val nativeAccess = listOf("--enable-native-access=ALL-UNNAMED")

// Bundle runtime/dist/<os>-<arch>/libpte_runtime.* and a Mac's libpte_mlx_runtime (runtime/build.sh) as native/<os>-<arch>/ in the jar,
// where ExecuTorchRuntime.default() finds it.
tasks.processResources {
    from(rootDir.resolve("../runtime/dist")) {
        include("*/libpte_runtime.*", "*/libpte_mlx_runtime.*")
        into("native")
    }
    from(rootDir.resolve("../runtime/dist/licenses")) { into("META-INF/licenses/executorch") }
}

tasks.jar {
    manifest { attributes("Enable-Native-Access" to "ALL-UNNAMED") }
    // The license asks that both go wherever the library does
    from(files("../LICENSE", "../NOTICE")) { into("META-INF") }
}

publishing {
    publications {
        create<MavenPublication>("library") {
            artifactId = "modelrt"
            from(components["java"])
            pom {
                name = "modelrt"
                description = "Converts models to ExecuTorch programs and runs them from Kotlin"
                url = "https://github.com/samging/AmieConversion"
                licenses { license { name = "Apache-2.0"; url = "https://www.apache.org/licenses/LICENSE-2.0" } }
                developers { developer { id = "samging" } }
                scm { url = "https://github.com/samging/AmieConversion"; connection = "scm:git:https://github.com/samging/AmieConversion.git" }
            }
        }
    }
}

tasks.test {
    useJUnitPlatform()
    jvmArgs(nativeAccess)
    // Conversions start Python; give them time.
    systemProperty("modelrt.root", rootDir.resolve("..").canonicalPath)
    testLogging { events("passed", "skipped", "failed"); showStandardStreams = true; exceptionFormat = org.gradle.api.tasks.testing.logging.TestExceptionFormat.FULL }
}
