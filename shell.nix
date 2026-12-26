{ pkgs ? import <nixpkgs> {} }:

let
  pythonEnv = pkgs.python3.withPackages (ps: with ps; [
    numpy
    scipy
    matplotlib
    pytest
    threadpoolctl
  ]);
in
pkgs.mkShell {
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
}
