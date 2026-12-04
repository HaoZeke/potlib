// MIT License
// Copyright 2023--present rgpot developers
//
// liborca_engine (enabled builds only): historical OrcaParams create, force,
// unsupported ops, malformed/unaligned configs, missing-plugin error text,
// and (when RGPOT_HAS_CACHE) native result-cache counts, charge/spin
// invalidation and shared-cache reopen. Reuses the ORCAPotTest fake `orca`
// fixture style. Registered only when the engine is built; load failure
// fails (no SKIP). Does not decode bytes as public ORCAParams.

#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

#include <capnp/message.h>
#include <capnp/serialize.h>
#include <catch2/catch_all.hpp>

#include "TestTempDir.hpp"
#include "rgpot/engine_c_abi.h"
#include "rgpot/units.hpp"

#include "OrcaParams.capnp.h"

using Catch::Matchers::ContainsSubstring;
using Catch::Matchers::WithinAbs;
namespace fs = std::filesystem;

namespace {

// Same fixture contract as ORCAPotTest: constant energy/gradient, MORead
// tracking via FAKE_ORCA_STATE / FAKE_ORCA_EXPECT_MOREAD.
const char *const kFakeOrca = R"SH(#!/usr/bin/env bash
set -euo pipefail
inp=$1
base=${inp%.inp}
state=${FAKE_ORCA_STATE:?}
n=0
if [[ -f "$state/count" ]]; then n=$(<"$state/count"); fi
n=$((n + 1))
echo "$n" > "$state/count"
cp "$inp" "$state/call$n.inp"
if [[ $(head -n 1 "$inp") == *" MORead"* ]]; then echo 1 > "$state/moread"; else echo 0 > "$state/moread"; fi
case "${FAKE_ORCA_EXPECT_MOREAD:-any}" in
  1) [[ $(<"$state/moread") == 1 ]] || { echo "MORead expected" >&2; exit 3; } ;;
  0) [[ $(<"$state/moread") == 0 ]] || { echo "MORead unexpected" >&2; exit 3; } ;;
esac
echo "gbw$n" > "$base.gbw"
cat > "$base.engrad" <<'ENG'
#
# Number of atoms
#
 2
#
# The current total energy in Eh
#
    -1.5
#
# The current gradient in Eh/bohr
#
    0.25
    0.0
    0.0
   -0.25
    0.0
    0.0
#
# The atomic numbers and current coordinates in Bohr
#
   1    0.0  0.0  0.0
   1    1.4  0.0  0.0
ENG
)SH";

struct EnvVar {
  EnvVar(const char *name, const std::string &value) : m_name(name) {
    if (const char *old = std::getenv(name)) {
      m_had = true;
      m_old = old;
    }
    ::setenv(name, value.c_str(), 1);
  }
  ~EnvVar() {
    if (m_had) {
      ::setenv(m_name.c_str(), m_old.c_str(), 1);
    } else {
      ::unsetenv(m_name.c_str());
    }
  }
  EnvVar(const EnvVar &) = delete;
  EnvVar &operator=(const EnvVar &) = delete;

private:
  std::string m_name;
  bool m_had = false;
  std::string m_old;
};

struct UnsetEnv {
  explicit UnsetEnv(const char *name) : m_name(name) {
    if (const char *old = std::getenv(name)) {
      m_had = true;
      m_old = old;
    }
    ::unsetenv(name);
  }
  ~UnsetEnv() {
    if (m_had) {
      ::setenv(m_name.c_str(), m_old.c_str(), 1);
    }
  }
  UnsetEnv(const UnsetEnv &) = delete;
  UnsetEnv &operator=(const UnsetEnv &) = delete;

private:
  std::string m_name;
  bool m_had = false;
  std::string m_old;
};

struct FakeOrca {
  rgpot::tests::TestTempDir dir{"rgpot-orca-engine-test"};
  fs::path bin;
  fs::path state;
  FakeOrca() {
    bin = dir.path() / "bin";
    state = dir.path() / "state";
    fs::create_directories(bin);
    fs::create_directories(state);
    const fs::path script = bin / "orca";
    {
      std::ofstream out(script);
      out << kFakeOrca;
    }
    fs::permissions(script, fs::perms::owner_all | fs::perms::group_read |
                                fs::perms::group_exec |
                                fs::perms::others_read |
                                fs::perms::others_exec);
  }
};

std::string encodeOrcaParams(const std::string &method, const std::string &basis,
                             int charge, int multiplicity,
                             const std::string &keywords,
                             const std::string &executable) {
  ::capnp::MallocMessageBuilder message;
  auto root = message.initRoot<::OrcaParams>();
  root.setMethod(method);
  root.setBasis(basis);
  root.setCharge(charge);
  root.setMultiplicity(multiplicity);
  root.setKeywords(keywords);
  root.setExecutable(executable);
  auto words = capnp::messageToFlatArray(message);
  auto bytes = words.asBytes();
  return std::string(reinterpret_cast<const char *>(bytes.begin()),
                     bytes.size());
}

struct Engine {
  void *handle = nullptr;
  decltype(&rgpot_engine_abi_version) abi_version = nullptr;
  decltype(&rgpot_engine_name) name = nullptr;
  decltype(&rgpot_engine_version) version = nullptr;
  decltype(&rgpot_engine_abi_stamp) abi_stamp = nullptr;
  decltype(&rgpot_engine_create) create = nullptr;
  decltype(&rgpot_engine_destroy) destroy = nullptr;
  decltype(&rgpot_engine_force) force = nullptr;
  decltype(&rgpot_engine_set_cache) set_cache = nullptr;
  decltype(&rgpot_engine_cache_counts) cache_counts = nullptr;
  decltype(&rgpot_engine_set_charge_spin) set_charge_spin = nullptr;
  decltype(&rgpot_engine_set_num_threads) set_num_threads = nullptr;
  decltype(&rgpot_engine_select_orbitals) select_orbitals = nullptr;
  decltype(&rgpot_engine_copy_orbitals) copy_orbitals = nullptr;
  decltype(&rgpot_engine_last_error) last_error = nullptr;

  void openRequired() {
    const char *path = std::getenv("RGPOT_ENGINE_ORCA");
    REQUIRE(path != nullptr);
    REQUIRE(path[0] != '\0');
    handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!handle) {
      const std::string dle = dlerror() ? dlerror() : "dlopen failed";
      FAIL(dle);
    }
    auto load = [&](const char *n) -> void * {
      void *sym = dlsym(handle, n);
      REQUIRE(sym != nullptr);
      return sym;
    };
    abi_version = reinterpret_cast<decltype(abi_version)>(
        load("rgpot_engine_abi_version"));
    name = reinterpret_cast<decltype(name)>(load("rgpot_engine_name"));
    version = reinterpret_cast<decltype(version)>(load("rgpot_engine_version"));
    abi_stamp =
        reinterpret_cast<decltype(abi_stamp)>(load("rgpot_engine_abi_stamp"));
    create = reinterpret_cast<decltype(create)>(load("rgpot_engine_create"));
    destroy = reinterpret_cast<decltype(destroy)>(load("rgpot_engine_destroy"));
    force = reinterpret_cast<decltype(force)>(load("rgpot_engine_force"));
    set_cache =
        reinterpret_cast<decltype(set_cache)>(load("rgpot_engine_set_cache"));
    cache_counts = reinterpret_cast<decltype(cache_counts)>(
        load("rgpot_engine_cache_counts"));
    set_charge_spin = reinterpret_cast<decltype(set_charge_spin)>(
        load("rgpot_engine_set_charge_spin"));
    set_num_threads = reinterpret_cast<decltype(set_num_threads)>(
        load("rgpot_engine_set_num_threads"));
    select_orbitals = reinterpret_cast<decltype(select_orbitals)>(
        load("rgpot_engine_select_orbitals"));
    copy_orbitals = reinterpret_cast<decltype(copy_orbitals)>(
        load("rgpot_engine_copy_orbitals"));
    last_error =
        reinterpret_cast<decltype(last_error)>(load("rgpot_engine_last_error"));
  }

  ~Engine() {
    if (handle) {
      dlclose(handle);
    }
  }
};

RgpotEnginePot *makePot(Engine &e, FakeOrca &fake, const std::string &params) {
  const char *old_path = std::getenv("PATH");
  // Caller must keep EnvVars alive; this helper only creates.
  (void)old_path;
  (void)fake;
  char err[1024] = {};
  RgpotEnginePot *pot =
      e.create(params.data(), params.size(), err, sizeof(err));
  INFO(err);
  REQUIRE(pot != nullptr);
  return pot;
}

} // namespace

TEST_CASE("orca engine loads ABI entry points", "[engine][orca][abi]") {
  Engine e;
  e.openRequired();
  REQUIRE(e.abi_version() == RGPOT_ENGINE_ABI_VERSION);
  REQUIRE(std::string(e.name()) == "orca");
  REQUIRE(std::string(e.version()).rfind("orca/", 0) == 0);
  const auto stamp = e.abi_stamp();
  REQUIRE(stamp.abi_major == RGPOT_ENGINE_ABI_VERSION);
  REQUIRE(stamp.abi_minor == RGPOT_ENGINE_ABI_MINOR);
}

TEST_CASE("orca engine missing plugin reports a meaningful load error",
          "[engine][orca][missing]") {
  const char *bad = "/nonexistent/liborca_engine.so";
  void *h = dlopen(bad, RTLD_NOW | RTLD_LOCAL);
  REQUIRE(h == nullptr);
  const char *err = dlerror();
  REQUIRE(err != nullptr);
  REQUIRE_THAT(std::string(err), ContainsSubstring("nonexistent"));
}

TEST_CASE("orca engine creates, evaluates and rejects unsupported ops",
          "[engine][orca]") {
  Engine e;
  e.openRequired();
  FakeOrca fake;
  const char *old_path = std::getenv("PATH");
  EnvVar path("PATH", fake.bin.string() + ":" + (old_path ? old_path : ""));
  EnvVar state("FAKE_ORCA_STATE", fake.state.string());
  UnsetEnv clear_rgpot("RGPOT_ORCA");
  UnsetEnv clear_orca("ORCA");
  UnsetEnv clear_exe("ORCA_EXE");

  const std::string params =
      encodeOrcaParams("HF", "STO-3G", 0, 1, "TightSCF", "");
  RgpotEnginePot *pot = makePot(e, fake, params);

  REQUIRE(e.set_num_threads(pot, 1, 1) == RGPOT_ENGINE_ERR_UNSUPPORTED);
  REQUIRE(e.select_orbitals(pot, 1) == RGPOT_ENGINE_ERR_UNSUPPORTED);
  REQUIRE(e.copy_orbitals(pot, 1, 2) == RGPOT_ENGINE_ERR_UNSUPPORTED);

#ifndef RGPOT_HAS_CACHE
  REQUIRE(e.set_cache(pot, "/tmp/unused-orca-cache") ==
          RGPOT_ENGINE_ERR_UNSUPPORTED);
  char err[256] = {};
  e.last_error(pot, err, sizeof(err));
  REQUIRE_THAT(std::string(err), ContainsSubstring("cache"));
#endif

  const std::array<double, 6> pos{{0, 0, 0, 0.74, 0, 0}};
  const std::array<int, 2> z{{1, 1}};
  const std::array<double, 9> box{};
  std::array<double, 6> forces{};
  double energy = 0;
  REQUIRE(e.force(pot, 2, pos.data(), z.data(), forces.data(), &energy, nullptr,
                  box.data(), nullptr, nullptr) == 0);
  REQUIRE_THAT(energy, WithinAbs(-1.5 * rgpot::units::HARTREE_TO_EV, 1e-9));
  REQUIRE_THAT(forces[0],
               WithinAbs(0.25 * rgpot::units::NEG_GRAD_TO_FORCE, 1e-9));
  REQUIRE(e.set_charge_spin(pot, 0, 0) == RGPOT_ENGINE_ERR_UNSUPPORTED);
  e.destroy(pot);
}

TEST_CASE("orca engine empty executable follows RGPOT_ORCA", "[engine][orca]") {
  Engine e;
  e.openRequired();
  FakeOrca fake;
  const fs::path named = fake.bin / "site-orca";
  fs::copy_file(fake.bin / "orca", named);
  EnvVar rgpot_orca("RGPOT_ORCA", named.string());
  EnvVar state("FAKE_ORCA_STATE", fake.state.string());
  EnvVar path("PATH", "/usr/bin:/bin");

  const std::string params = encodeOrcaParams("HF", "STO-3G", 0, 1, "", "");
  RgpotEnginePot *pot = makePot(e, fake, params);
  const std::array<double, 6> pos{{0, 0, 0, 0.74, 0, 0}};
  const std::array<int, 2> z{{1, 1}};
  const std::array<double, 9> box{};
  std::array<double, 6> forces{};
  double energy = 0;
  REQUIRE(e.force(pot, 2, pos.data(), z.data(), forces.data(), &energy, nullptr,
                  box.data(), nullptr, nullptr) == 0);
  REQUIRE_THAT(energy, WithinAbs(-1.5 * rgpot::units::HARTREE_TO_EV, 1e-9));
  e.destroy(pot);
}

TEST_CASE("orca engine audits empty, unaligned and erroneous configs",
          "[engine][orca][config]") {
  Engine e;
  e.openRequired();
  FakeOrca fake;
  const char *old_path = std::getenv("PATH");
  EnvVar path("PATH", fake.bin.string() + ":" + (old_path ? old_path : ""));
  EnvVar state("FAKE_ORCA_STATE", fake.state.string());
  UnsetEnv clear_rgpot("RGPOT_ORCA");

  char err[1024] = {};
  REQUIRE(e.create(nullptr, 0, err, sizeof(err)) == nullptr);
  REQUIRE_THAT(std::string(err), ContainsSubstring("params message"));

  // Length not a multiple of eight.
  char odd[7] = {};
  REQUIRE(e.create(odd, 7, err, sizeof(err)) == nullptr);
  REQUIRE_THAT(std::string(err), ContainsSubstring("word-aligned"));

  // Valid length, deliberately unaligned pointer: EngineTable copies, then
  // the typed OrcaParams reader must still succeed.
  const std::string good =
      encodeOrcaParams("HF", "STO-3G", 0, 1, "", fake.bin.string() + "/orca");
  std::vector<char> padded(good.size() + 16);
  char *unaligned = padded.data() + 1;
  REQUIRE(reinterpret_cast<std::uintptr_t>(unaligned) % 8 != 0);
  std::memcpy(unaligned, good.data(), good.size());
  RgpotEnginePot *from_unaligned =
      e.create(unaligned, good.size(), err, sizeof(err));
  INFO(err);
  REQUIRE(from_unaligned != nullptr);
  e.destroy(from_unaligned);

  const std::string empty_method =
      encodeOrcaParams("", "STO-3G", 0, 1, "", fake.bin.string() + "/orca");
  REQUIRE(e.create(empty_method.data(), empty_method.size(), err,
                   sizeof(err)) == nullptr);
  REQUIRE_THAT(std::string(err), ContainsSubstring("method"));

  const std::string bad_mult =
      encodeOrcaParams("HF", "STO-3G", 0, 0, "", fake.bin.string() + "/orca");
  REQUIRE(e.create(bad_mult.data(), bad_mult.size(), err, sizeof(err)) ==
          nullptr);
  REQUIRE_THAT(std::string(err), ContainsSubstring("multiplicity"));

  const std::string ok =
      encodeOrcaParams("HF", "STO-3G", 0, 1, "", fake.bin.string() + "/orca");
  RgpotEnginePot *pot = e.create(ok.data(), ok.size(), err, sizeof(err));
  REQUIRE(pot != nullptr);
  REQUIRE(e.set_charge_spin(pot, 0, 4) == 0);
  const std::array<double, 6> pos{{0, 0, 0, 0.74, 0, 0}};
  const std::array<int, 2> z{{1, 1}};
  const std::array<double, 9> box{};
  std::array<double, 6> forces{};
  double energy = 0;
  REQUIRE(e.force(pot, 2, pos.data(), z.data(), forces.data(), &energy, nullptr,
                  box.data(), nullptr, nullptr) == RGPOT_ENGINE_ERR_EVAL);
  e.destroy(pot);
}

#ifdef RGPOT_HAS_CACHE
TEST_CASE("orca engine caches compute and hit counts",
          "[engine][orca][cache]") {
  Engine e;
  e.openRequired();
  FakeOrca fake;
  const char *old_path = std::getenv("PATH");
  EnvVar path("PATH", fake.bin.string() + ":" + (old_path ? old_path : ""));
  EnvVar state("FAKE_ORCA_STATE", fake.state.string());
  UnsetEnv clear_rgpot("RGPOT_ORCA");

  const std::string params = encodeOrcaParams("HF", "STO-3G", 0, 1, "", "");
  RgpotEnginePot *pot = makePot(e, fake, params);
  auto cache_dir =
      (fs::temp_directory_path() / "orca-engine-cache-XXXXXX").string();
  REQUIRE(mkdtemp(cache_dir.data()) != nullptr);
  REQUIRE(e.set_cache(pot, (cache_dir + "/results").c_str()) == 0);

  const std::array<double, 6> pos{{0, 0, 0, 0.74, 0, 0}};
  const std::array<int, 2> z{{1, 1}};
  const std::array<double, 9> box{};
  std::array<double, 6> forces{};
  double energy = 0;
  REQUIRE(e.force(pot, 2, pos.data(), z.data(), forces.data(), &energy, nullptr,
                  box.data(), nullptr, nullptr) == 0);
  uint64_t computed = 0, served = 0;
  REQUIRE(e.cache_counts(pot, &computed, &served) == 0);
  REQUIRE(computed == 1);
  REQUIRE(served == 0);
  REQUIRE(e.force(pot, 2, pos.data(), z.data(), forces.data(), &energy, nullptr,
                  box.data(), nullptr, nullptr) == 0);
  REQUIRE(e.cache_counts(pot, &computed, &served) == 0);
  REQUIRE(computed == 1);
  REQUIRE(served == 1);
  e.set_cache(pot, nullptr);
  e.destroy(pot);
  fs::remove_all(cache_dir);
}

TEST_CASE("orca engine charge/spin invalidates cache and orbitals",
          "[engine][orca][cache][spin]") {
  Engine e;
  e.openRequired();
  FakeOrca fake;
  const char *old_path = std::getenv("PATH");
  EnvVar path("PATH", fake.bin.string() + ":" + (old_path ? old_path : ""));
  EnvVar state("FAKE_ORCA_STATE", fake.state.string());
  UnsetEnv clear_rgpot("RGPOT_ORCA");

  const std::string params = encodeOrcaParams("HF", "STO-3G", 0, 1, "", "");
  RgpotEnginePot *pot = makePot(e, fake, params);
  auto cache_dir =
      (fs::temp_directory_path() / "orca-engine-spin-XXXXXX").string();
  REQUIRE(mkdtemp(cache_dir.data()) != nullptr);
  REQUIRE(e.set_cache(pot, (cache_dir + "/results").c_str()) == 0);

  const std::array<double, 6> pos{{0, 0, 0, 0.74, 0, 0}};
  const std::array<double, 6> pos2{{0, 0, 0, 0.80, 0, 0}};
  const std::array<int, 2> z{{1, 1}};
  const std::array<double, 9> box{};
  std::array<double, 6> forces{};
  double energy = 0;
  auto moread = [&] {
    std::ifstream in(fake.state / "moread");
    int v = -1;
    in >> v;
    return v;
  };

  REQUIRE(e.force(pot, 2, pos.data(), z.data(), forces.data(), &energy, nullptr,
                  box.data(), nullptr, nullptr) == 0);
  REQUIRE(moread() == 0);
  REQUIRE(e.force(pot, 2, pos2.data(), z.data(), forces.data(), &energy, nullptr,
                  box.data(), nullptr, nullptr) == 0);
  REQUIRE(moread() == 1);

  uint64_t computed = 0, served = 0;
  REQUIRE(e.cache_counts(pot, &computed, &served) == 0);
  const uint64_t before = computed;
  REQUIRE(e.set_charge_spin(pot, 1, 2) == 0);
  REQUIRE(e.force(pot, 2, pos.data(), z.data(), forces.data(), &energy, nullptr,
                  box.data(), nullptr, nullptr) == 0);
  REQUIRE(e.cache_counts(pot, &computed, &served) == 0);
  REQUIRE(computed == before + 1);
  REQUIRE(moread() == 0);
  e.set_cache(pot, nullptr);
  e.destroy(pot);
  fs::remove_all(cache_dir);
}

TEST_CASE("orca engine shares a result cache across handles",
          "[engine][orca][cache]") {
  Engine e;
  e.openRequired();
  FakeOrca fake;
  const char *old_path = std::getenv("PATH");
  EnvVar path("PATH", fake.bin.string() + ":" + (old_path ? old_path : ""));
  EnvVar state("FAKE_ORCA_STATE", fake.state.string());
  UnsetEnv clear_rgpot("RGPOT_ORCA");

  const std::string params = encodeOrcaParams("HF", "STO-3G", 0, 1, "", "");
  RgpotEnginePot *a = makePot(e, fake, params);
  RgpotEnginePot *b = makePot(e, fake, params);
  auto cache_dir =
      (fs::temp_directory_path() / "orca-engine-shared-XXXXXX").string();
  REQUIRE(mkdtemp(cache_dir.data()) != nullptr);
  const auto db = cache_dir + "/results";
  REQUIRE(e.set_cache(a, db.c_str()) == 0);
  const std::array<double, 6> pos{{0, 0, 0, 0.9, 0, 0}};
  const std::array<int, 2> z{{1, 1}};
  const std::array<double, 9> box{};
  std::array<double, 6> forces{};
  double energy = 0;
  REQUIRE(e.force(a, 2, pos.data(), z.data(), forces.data(), &energy, nullptr,
                  box.data(), nullptr, nullptr) == 0);
  REQUIRE(e.set_cache(a, nullptr) == 0);
  REQUIRE(e.set_cache(b, db.c_str()) == 0);
  uint64_t computed = 0, served = 0;
  REQUIRE(e.force(b, 2, pos.data(), z.data(), forces.data(), &energy, nullptr,
                  box.data(), nullptr, nullptr) == 0);
  REQUIRE(e.cache_counts(b, &computed, &served) == 0);
  REQUIRE(computed == 0);
  REQUIRE(served == 1);
  e.set_cache(b, nullptr);
  e.destroy(a);
  e.destroy(b);
  fs::remove_all(cache_dir);
}
#endif
