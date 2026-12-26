{
  description = "cymbal-lab: Cymbal Physical Modeling Research Environment (Single-Thread Safe)";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs = { self, nixpkgs }:
    let
      systems = [ "x86_64-linux" "aarch64-linux" ];
      forAllSystems = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});
    in
    {
      devShells = forAllSystems (pkgs:
        let
          pythonEnv = pkgs.python3.withPackages (ps: with ps; [
            numpy
            scipy
            matplotlib
            pytest
            threadpoolctl
          ]);
        in
        {
          default = pkgs.mkShell {
            packages = [ pythonEnv ];
            shellHook = ''
              export PYTHONPATH="$PWD/src:$PYTHONPATH"
              export MPLBACKEND="Agg"
              export OPENBLAS_NUM_THREADS=1
              export OMP_NUM_THREADS=1
              export MKL_NUM_THREADS=1
              export NUMEXPR_NUM_THREADS=1
              export BLIS_NUM_THREADS=1
            '';
          };
        });
    };
}
