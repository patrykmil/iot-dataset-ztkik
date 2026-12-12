{
  description = "Latex";
  inputs.nixpkgs.url = "https://channels.nixos.org/nixos-26.05/nixexprs.tar.xz";
  outputs =
    { nixpkgs, ... }:
    {
      devShells.x86_64-linux =
        let
          pkgs = nixpkgs.legacyPackages.x86_64-linux;

          myShell = pkgs.mkShell {
            packages = with pkgs; [
              texliveFull
              tex-fmt
              librsvg
			  python313Packages.python-pptx
            ];
          };
        in
        {
          default = myShell;
        };
    };
}
