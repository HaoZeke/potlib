# Private wire layout for the eOn-compatible ORCA engine plugin
# (liborca_engine). This is NOT the public rgconf PotentialConfig.orca /
# ORCAParams arm. Installs to include/rgpot/engine/eon_orca/ for `capnp
# encode` of eOn params_path messages. Field ordinals match the historical
# eOn / HaoZeke/potlib OrcaParams layout (method @0).

@0xa7d2c25be274f433;

struct OrcaParams {
  method       @0 :Text = "HF";
  basis        @1 :Text = "STO-3G";
  charge       @2 :Int32 = 0;
  multiplicity @3 :Int32 = 1;
  keywords     @4 :Text = "";
  executable   @5 :Text = "";
}
