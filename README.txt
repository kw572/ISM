README

This script performs in silico mutagenesis (ISM) to interpret a trained ResNeXt-based scATAC-seq model by quantifying how single-nucleotide substitutions affect predicted chromatin accessibility across individual cells. Given a genomic region (chr-start-end), a reference genome FASTA, a trained model checkpoint (best_model.pth), and a cell annotation TSV, the pipeline extracts the reference DNA sequence, computes baseline accessibility predictions, performs ISM at every position, and derives reference-weighted nucleotide importance scores. ISM scores are aggregated by cell type and written to per-position TSV files for quantitative inspection, and sequence logos are generated to visualize cell-type-specific regulatory grammar. The script is fully consistent with the original training architecture, does not require an h5ad file, and supports CPU, Apple MPS, or CUDA execution.


#EXAMPLE:atoh1a_enh6
##ISM analysis

python ism.py \
  --region 8-29607263-29607762 \
  --genome Danio_rerio.GRCz11.dna.toplevel.fa \
  --ckpt best_model.pth \
  --anno ear_anno.tsv \
  --out-prefix ism_atoh1a \
  --device cpu

##Generate pseduo-meme for top score sites
python ism_tsv_to_multi_meme.py \
  --tsv ism_atoh1a_eh6_tsv/Crista_SCs.tsv \
  --prefix ism_atoh1a_eh6_Crista_SCs \
  --window 15 \
  --top-k 10 \                    
  --min-dist 20                 
          
##Annotate motifs by tomtom
tomtom \
  -oc tomtom_ism_atoh1a_Crista_SCs \
  -dist pearson \
  -evalue \
  ism_atoh1a_eh6_Crista_SCs.meme \
  ~/Desktop/meme-5.5.9/motif_databases/CIS-BP_2.00/Danio_rerio.meme