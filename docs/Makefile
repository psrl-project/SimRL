# Minimal makefile for Sphinx documentation

SPHINXOPTS    ?=
SPHINXBUILD   ?= sphinx-build
SOURCEDIR     = .
BUILDDIR      = _build

help:
	@$(SPHINXBUILD) -M help "$(SOURCEDIR)" "$(BUILDDIR)" $(SPHINXOPTS) $(O)

.PHONY: help Makefile figures

# Redraw every committed figure from its script. Keep it in `.PHONY`: a directory
# named `figures` exists, so make would otherwise call this target up to date.
figures:
	cd figures && python draw_capabilities.py && python draw_layers.py \
	    && python draw_system_map.py && python draw_verl_alignment.py \
	    && python replay/render_demo.py

# Catch-all: route unknown targets to Sphinx's "make mode".
%: Makefile
	@$(SPHINXBUILD) -M $@ "$(SOURCEDIR)" "$(BUILDDIR)" $(SPHINXOPTS) $(O)

# Auto-reloading dev server. Requires `pip install sphinx-autobuild`.
livehtml:
	sphinx-autobuild "$(SOURCEDIR)" "$(BUILDDIR)/html" $(SPHINXOPTS) $(O)

# What CI runs: warnings become errors, so an orphaned page or a broken
# cross-reference fails the build rather than shipping silently.
strict:
	@$(SPHINXBUILD) -M html "$(SOURCEDIR)" "$(BUILDDIR)" -W --keep-going $(SPHINXOPTS) $(O)

clean:
	rm -rf $(BUILDDIR)
