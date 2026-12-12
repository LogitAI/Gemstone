rootProject.name = "Gemstone"
enableFeaturePreview("TYPESAFE_PROJECT_ACCESSORS")

pluginManagement {
    repositories {
        google {
            mavenContent {
                includeGroupAndSubgroups("androidx")
                includeGroupAndSubgroups("com.android")
                includeGroupAndSubgroups("com.google")
            }
        }
        mavenCentral {
            // `org.thisisthepy.compose.*:1.11.1-ext.2` POMs on Maven Central (ext.5 carries the marker) omit Gradle's
            // `published-with-gradle-metadata` marker comment, so Gradle must be told to read `.module`
            // metadata alongside `.pom` to resolve KMP platform variants and plugin runtime elements.
            metadataSources {
                gradleMetadata()
                mavenPom()
            }
        }
        // toolchain's Gradle plugin and packpack resolve from mavenLocal (`./gradlew :toolchain:publishToMavenLocal` in
        // toolchain; in CI the thisisthepy-maven-local action). Owner, 2026-12-11, via the team leader: nothing is
        // published to Maven Central, everything thisisthepy builds is consumed from mavenLocal (this replaces the
        // owner's 2026-11-22 "배포된 아티팩트로" plan of dropping this block once they were on Central).
        // Nothing else may come from there.
        mavenLocal {
            content { includeGroupAndSubgroups("org.thisisthepy.python") }
        }
        gradlePluginPortal()
        maven {
            url = uri("https://maven.pkg.jetbrains.space/public/p/compose/dev")
        }
    }
}

dependencyResolutionManagement {
    repositories {
        google {
            mavenContent {
                includeGroupAndSubgroups("androidx")
                includeGroupAndSubgroups("com.android")
                includeGroupAndSubgroups("com.google")
            }
        }
        mavenCentral {
            // `org.thisisthepy.compose.*:1.11.1-ext.2` POMs on Maven Central (ext.5 carries the marker) omit Gradle's
            // `published-with-gradle-metadata` marker comment, so Gradle must be told to read `.module`
            // metadata alongside `.pom` to resolve KMP platform variants and plugin runtime elements.
            metadataSources {
                gradleMetadata()
                mavenPom()
            }
        }
        // toolchain's Gradle plugin and packpack resolve from mavenLocal (`./gradlew :toolchain:publishToMavenLocal` in
        // toolchain; in CI the thisisthepy-maven-local action). Owner, 2026-12-11, via the team leader: nothing is
        // published to Maven Central, everything thisisthepy builds is consumed from mavenLocal (this replaces the
        // owner's 2026-11-22 "배포된 아티팩트로" plan of dropping this block once they were on Central).
        // Nothing else may come from there.
        mavenLocal {
            content {
                includeGroupAndSubgroups("org.thisisthepy.python")
                // PMP's runtime (`PythonBootstrap`), unpublished too (#42 device load check), and
                // python-multiplatform-ksp, whose `typedpython-gate` zip toolchain's typedpythonCheck resolves
                // (team leader, 2026-12-12, #297)
                includeModuleByRegex("org\\.thisisthepy", "python-multiplatform(-android|-ksp)?")
            }
        }
        maven {
            url = uri("https://jogamp.org/deployment/maven")
            url = uri("https://packages.jetbrains.team/maven/p/kpm/public/")
            url = uri("https://packages.jetbrains.team/maven/p/ij/intellij-dependencies/")
        }
    }
}

plugins {
    id("org.gradle.toolchains.foojay-resolver-convention").version("1.0.0")
}

include(":app")
