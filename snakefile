SAMPLES = ["BADANY_1", "BADANY_2"]
LTP_TEMP_DIR = "scripts/LTP/temp"

# --- 1. Finall goal of the pipeline ---
rule all:
    input:
        expand(
            f"{LTP_TEMP_DIR}/{{sample}}_{{metric}}.npy",
            sample=SAMPLES,
            metric=["p300", "alpha", "ssvep"]
        )

# --- 2. Step 1: Loading & initial preprocessing  ---
rule load:
    input:
        raw = "raw_data/{sample}/RAW/"
    output:
        data = f"scripts/data/RAW/{{sample}}.tiff",
        tags = f"scripts/data/TAGS/{{sample}}.csv"
    params:
        montage = "A1 A2"
    shell:
        """
        python scripts/load.py \
            --name "{wildcards.sample}" \
            --path "{input.raw}" \
            --montage {params.montage}
        """

# --- 3. Step 2: Preprocessing LTP ---
rule LTP_preprocess:
    input:
        data = "scripts/data/RAW/{sample}.tiff",
        tags = "scripts/data/TAGS/{sample}.csv"
    output:
        p300  = f"{LTP_TEMP_DIR}/{{sample}}_p300.npy",
        alpha = f"{LTP_TEMP_DIR}/{{sample}}_alpha.npy",
        ssvep = f"{LTP_TEMP_DIR}/{{sample}}_ssvep.npy"
    params:
        fs = 512,
        out_dir = LTP_TEMP_DIR
    shell:
        """
        python scripts/LTP/preprocess.py \
            --name "{wildcards.sample}" \
            --data-path "{input.data}" \
            --tag-path "{input.tags}" \
            --save-path "{params.out_dir}" \
            --fs {params.fs}
        """