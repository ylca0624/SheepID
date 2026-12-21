#!/usr/bin/env Rscript
# Construct an unrooted neighbor-joining tree from the 26-autosome 1 - IBS matrix.
args <- commandArgs(trailingOnly=TRUE)
if (length(args)!=3) stop('Usage: Rscript 03_build_nj_tree.R sheep1289_26chr_1minusIBS.mdist sheep1289_26chr_1minusIBS.mdist.id output.newick')
suppressPackageStartupMessages(library(ape))
x <- as.matrix(read.table(args[1],header=FALSE,check.names=FALSE))
ids <- read.table(args[2],header=FALSE,stringsAsFactors=FALSE)
stopifnot(nrow(x)==1289,ncol(x)==1289,nrow(ids)==1289,!anyDuplicated(ids[,2]),all(is.finite(x)),max(abs(x-t(x)))<1e-7,max(abs(diag(x)))<1e-7)
dimnames(x) <- list(ids[,2],ids[,2]); tree <- nj(as.dist(x))
stopifnot(length(tree$tip.label)==1289,setequal(tree$tip.label,ids[,2]))
write.tree(tree,file=args[3],digits=15)
cat('n=',length(tree$tip.label),' negative_edges=',sum(tree$edge.length<0),' ape=',as.character(packageVersion('ape')),' R=',as.character(getRversion()),'\n')
