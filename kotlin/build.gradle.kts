import org.jetbrains.kotlin.gradle.dsl.JvmTarget

plugins {
    kotlin("jvm") version "2.3.0"
    application
}

group = "amie"
version = "0.1.0"

repositories { mavenCentral() }

dependencies {
    testImplementation(kotlin("test"))
}

// The Foreign Function & Memory API (java.lang.foreign) is final from Java 22.
java {
    sourceCompatibility = JavaVersion.VERSION_22
    targetCompatibility = JavaVersion.VERSION_22
}
kotlin { compilerOptions { jvmTarget.set(JvmTarget.JVM_22) } }

// The runtime library calls native code; allow it without the JVM's warning.
val nativeAccess = listOf("--enable-native-access=ALL-UNNAMED")

application {
    mainClass.set("amie.cli.MainKt")
    applicationDefaultJvmArgs = nativeAccess
}

// Bundle runtime/dist/<os>-<arch>/libamie_runtime.* (runtime/build.sh) as native/<os>-<arch>/ in the jar,
// where ExecuTorchRuntime.default() finds it.
tasks.processResources {
    from(rootDir.resolve("../runtime/dist")) {
        include("*/libamie_runtime.*")
        into("native")
    }
}

tasks.jar {
    manifest { attributes("Enable-Native-Access" to "ALL-UNNAMED") }
}

tasks.test {
    useJUnitPlatform()
    jvmArgs(nativeAccess)
    // Conversions start Python; give them time.
    systemProperty("amie.root", rootDir.resolve("..").canonicalPath)
    testLogging { events("passed", "skipped", "failed"); showStandardStreams = true; exceptionFormat = org.gradle.api.tasks.testing.logging.TestExceptionFormat.FULL }
}

tasks.named<JavaExec>("run") {
    workingDir = rootDir.resolve("..")
}
