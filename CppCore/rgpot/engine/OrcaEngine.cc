// MIT License — eOn-compatible ORCA engine plugin (liborca_engine).
// Configuration is the private historical OrcaParams message, not public
// ORCAParams. Evaluation uses released ORCAPot through EngineTable.

#include "rgpot/ORCAPot/ORCAPot.hpp"
#include "rgpot/engine/EngineTable.hpp"
#include "rgpot/engine/eon_orca/OrcaParamsReader.hpp"

#include <memory>
#include <string>

namespace rgpot::engine {

const char *backend_name() { return "orca"; }

Created create(const void *config, std::size_t config_len) {
  Created out;
  try {
    ORCAConfig cfg = eon_orca::readOrcaParamsMessage(config, config_len);
    auto pot = std::make_unique<ORCAPot>(cfg);
    ORCAPot *raw = pot.get();
    auto backend = std::make_unique<Backend>();
    backend->pot = std::move(pot);
    backend->set_charge_spin = [raw](int charge, int spin) {
      if (spin < 1) {
        throw Unsupported("orca spin multiplicity must be >= 1; got " +
                          std::to_string(spin));
      }
      raw->setChargeMultiplicity(charge, spin);
    };
    out.backend = std::move(backend);
  } catch (const std::exception &e) {
    out.error = e.what();
  } catch (...) {
    out.error = "rgpot_engine_create(orca): unknown exception";
  }
  return out;
}

} // namespace rgpot::engine
