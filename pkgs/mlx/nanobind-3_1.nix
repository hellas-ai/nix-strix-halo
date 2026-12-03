{
  nanobind,
  fetchFromGitHub,
}:

nanobind.overridePythonAttrs rec {
  version = "3.1.0";

  src = fetchFromGitHub {
    owner = "wjakob";
    repo = "nanobind";
    tag = "v${version}";
    fetchSubmodules = true;
    hash = "sha256-k7TIsx+BcOaZKC01cMs4ZqCWG2uWbx1TkilbMq1qkdI=";
  };
}
