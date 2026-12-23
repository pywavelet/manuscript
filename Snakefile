# Build from the exact figure PDFs used for the article.
rule manuscript_figures:
    input:
        "figures/{name}.pdf"
    output:
        "src/tex/figures/{name}.pdf"
    shell:
        "cp {input:q} {output:q}"
