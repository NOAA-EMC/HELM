# Build and maintain the documentation

Install Python 3.11 or newer, Doxygen, and doxybook2 1.5.0, then from the repository root:

```sh
python -m venv .venv-docs
. .venv-docs/bin/activate
python -m pip install -r requirements-docs.txt
python scripts/build_docs.py
```

Open `site/index.html` through a local HTTP server, for example
`python -m http.server --directory site`. Rebuild after source changes.
The build writes generated files to `site/` and `.docs-build/`; neither is
source material. The native API uses Doxygen XML converted to Markdown by doxybook2 and rendered
by Zensical. Install the [doxybook2 1.5.0 release](https://github.com/matusnovak/doxybook2/releases/tag/v1.5.0) for your platform and make `doxybook2` available on `PATH`. Python API pages use Zensical's mkdocstrings compatibility support.

Write tutorials for learning, how-to guides for tasks, reference for facts,
and explanation for context. Check examples and claims against the relevant
library's implementation and tests. The existing library READMEs remain the
source of their detailed instructions.

## Publishing

The documentation workflow builds and tests the site for pull requests. After a
successful build on `develop`, it uploads `site/` and deploys it to GitHub
Pages; a manual run on `develop` can also deploy. In the repository's **Settings
→ Pages**, set the build and deployment source to **GitHub Actions**. Deployment
uses the `github-pages` environment and may require approval if that environment
has protection rules.
