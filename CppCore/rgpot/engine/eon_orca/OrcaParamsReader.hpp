#pragma once
// MIT License
// Copyright 2023--present rgpot developers
//
// Fully typed reader for the private historical OrcaParams message used by
// liborca_engine. Never treats the bytes as public ORCAParams.

#include <capnp/message.h>
#include <capnp/serialize.h>
#include <kj/io.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "OrcaParams.capnp.h"
#include "rgpot/ORCAPot/ORCAPot.hpp"

namespace rgpot::engine::eon_orca {

/// Historical empty-executable lookup: RGPOT_ORCA, then ORCA, then ORCA_EXE.
inline std::string resolveHistoricalExecutable(const std::string &configured) {
  if (!configured.empty()) {
    return configured;
  }
  for (const char *name : {"RGPOT_ORCA", "ORCA", "ORCA_EXE"}) {
    if (const char *env = std::getenv(name)) {
      if (env[0] != '\0') {
        return env;
      }
    }
  }
  return {};
}

inline ORCAConfig orcaConfigFromOrcaParams(const ::OrcaParams::Reader &params) {
  ORCAConfig cfg;
  cfg.method = params.getMethod();
  cfg.basis = params.getBasis();
  cfg.charge = params.getCharge();
  cfg.multiplicity = params.getMultiplicity();
  cfg.keywords = params.getKeywords();
  cfg.executable = resolveHistoricalExecutable(params.getExecutable());
  return cfg;
}

/// Decode a Cap'n Proto flat-array OrcaParams message. Length must be a
/// multiple of eight. An unaligned pointer is copied into a word-aligned
/// buffer before FlatArrayMessageReader (same contract as EngineTable).
inline ORCAConfig readOrcaParamsMessage(const void *config,
                                        std::size_t config_len) {
  if (config == nullptr || config_len == 0 ||
      config_len % sizeof(capnp::word) != 0) {
    throw std::invalid_argument(
        "rgpot_engine_create(orca): OrcaParams message is empty or not "
        "word-aligned");
  }
  std::vector<capnp::word> aligned;
  const capnp::word *words_ptr =
      reinterpret_cast<const capnp::word *>(config);
  if (reinterpret_cast<std::uintptr_t>(config) % alignof(capnp::word) != 0) {
    aligned.resize(config_len / sizeof(capnp::word));
    std::memcpy(aligned.data(), config, config_len);
    words_ptr = aligned.data();
  }
  const kj::ArrayPtr<const capnp::word> words(
      words_ptr, config_len / sizeof(capnp::word));
  capnp::FlatArrayMessageReader reader(words);
  return orcaConfigFromOrcaParams(reader.getRoot<::OrcaParams>());
}

} // namespace rgpot::engine::eon_orca
