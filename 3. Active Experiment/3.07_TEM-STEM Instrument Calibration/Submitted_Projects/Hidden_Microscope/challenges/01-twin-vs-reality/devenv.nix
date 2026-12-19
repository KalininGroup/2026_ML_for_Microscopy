{
  pkgs,
  lib,
  config,
  inputs,
  ...
}: let
  qtRuntimeLibs = with pkgs; [
    glib
    zlib
    libGL
    fontconfig
    freetype
    dbus
    libxkbcommon
    xorg.libX11
    xorg.libxcb
  ];
in {
  env = {
    GREET = "devenv";
    QT_API = "PyQt5";
    LD_LIBRARY_PATH = lib.makeLibraryPath qtRuntimeLibs;
  };

  packages = [pkgs.git] ++ qtRuntimeLibs;

  languages.python = {
    enable = true;
    uv = {
      enable = true;
      sync.enable = true;
    };
  };
}
