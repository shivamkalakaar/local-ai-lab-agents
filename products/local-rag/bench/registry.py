"""Pinned sources and the datasets built from them. Every file is pinned to a repository revision and checked by
size and by SHA-256 (files kept in Git LFS) or by its Git object ID (files kept in Git); fetch.py records the SHA-256
of every file it writes. Licenses and permitted uses were checked against the sources on CHECKED."""
from dataclasses import dataclass, field

HF = "https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}"
GH = "https://raw.githubusercontent.com/{repo}/{rev}/{path}"


@dataclass(frozen=True)
class File:
    path: str
    size: int
    sha256: str | None = None
    git_sha1: str | None = None


@dataclass(frozen=True)
class Source:
    host: str  # "hf" or "github"
    repo: str
    rev: str
    files: tuple
    license: str
    homepage: str

    def url(self, path):
        return (HF if self.host == "hf" else GH).format(repo=self.repo, rev=self.rev, path=path)


SOURCES = {
    "hotpot_qa": Source("hf", "hotpotqa/hotpot_qa", "1908d6afbbead072334abe2965f91bd2709910ab", (
        File("distractor/validation-00000-of-00001.parquet", 27452575,
             sha256="c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6"),
    ), "CC BY-SA 4.0", "https://hotpotqa.github.io/"),
    "mteb-hotpotqa": Source("hf", "mteb/hotpotqa", "60b39fafe9b0b81ce6be80c295de49ace5b7a14e", (
        File("corpus.jsonl", 1790005586, sha256="5283b57b606840486350b29eed65298c6da1d81f316a543eda9fff0aa1eceec3"),
        File("queries.jsonl", 14989770, sha256="da69baa25fe71a7058a18b86a443118eec8b1ca7456ab6a63127357bc2dc9c09"),
        File("qrels/dev.tsv", 392210, git_sha1="ce0aac7d6a70dde4f5e0095e31e273b1c162d0e0"),
        File("qrels/test.tsv", 532620, git_sha1="da393d2c37edd85c8f710f37d4a75de1c4c42d19"),
    ), "CC BY-SA 4.0", "https://github.com/beir-cellar/beir"),
    "multihoprag": Source("hf", "yixuantt/MultiHopRAG", "71ac0d0bd1f951d2d6b70311f7d2ae404e1ffa82", (
        File("MultiHopRAG.json", 5171312, git_sha1="fcb9efe65c7730dd4126a42afb6c2c7e45721ebb"),
        File("corpus.json", 6785567, git_sha1="bb98345ef3921312aad05fd117b5a3e39888de2c"),
    ), "ODC-BY", "https://github.com/yixuantt/MultiHop-RAG"),
    "mteb-nq": Source("hf", "mteb/nq", "b84726e65fd226125cf7c0cbeeb5c214d49e8187", (
        File("corpus.jsonl", 1460859840, sha256="309dd1d9e18d80e7703b4c0682d3533463e65645ac27278ceb6c3d6c5aa90f90"),
        File("queries.jsonl", 275763, sha256="53253977f9213bc84968ffdbf4ed70f5a00b57ee9b2db765352cf894c80d620a"),
        File("qrels/test.tsv", 87138, git_sha1="879227fa84592ccbea29caece00ce18d0d7f1c53"),
    ), "CC BY-SA 3.0 (Natural Questions); the mirror's card says CC BY-NC-SA 3.0",
        "https://ai.google.com/research/NaturalQuestions"),
    "mteb-fiqa": Source("hf", "mteb/fiqa", "5e59eeb3a7df6b85882112b747008547c21587ea", (
        File("corpus.jsonl", 47027289, sha256="a5e31bffdcbab9dbe0ff849faa170a6e71b60587ff3a99a4272584183e64d729"),
        File("queries.jsonl", 599879, sha256="95edd2939eda9de0b5bdae18352eb9b677a133d5965ec55dc911c863f9af7bb9"),
        File("qrels/dev.tsv", 18327, git_sha1="abb5799d5c1105cf2663ca9f01e1917b18f565e1"),
        File("qrels/test.tsv", 25256, git_sha1="4e4ef51a72222ce611f6c36b8c7c02d32e370e81"),
    ), "not stated by FiQA-2018; BEIR's mirror lists CC BY-SA 4.0", "https://sites.google.com/view/fiqa/"),
    "mteb-finqa": Source("hf", "mteb/FinQARetrieval", "18dbd07c4e9dc8328d10a53b98f3caad6b7e07d9", (
        File("corpus/test-00000-of-00001.parquet", 697844,
             sha256="2a6990a82516d6da1498f9349701a3ac23ddaec4a30af06ecd36781a64d35156"),
        File("queries/test-00000-of-00001.parquet", 56937,
             sha256="7189bda40f2a41a329bc512b72420a8c877767fea27546f1273836eeee6566ad"),
        File("qrels/test-00000-of-00001.parquet", 11192,
             sha256="67e146fefd6ada3f21f48cd1331251a33ad390347575825a081a48ac9d2ec001"),
    ), "MIT (FinQA)", "https://github.com/embeddings-benchmark/mteb"),
    "mteb-financebench": Source("hf", "mteb/FinanceBenchRetrieval", "c5215673492044833ff5e0dfd9b5fa848d5df0f2", (
        File("corpus/test-00000-of-00001.parquet", 118625,
             sha256="5ed22e1ebf4cd05e5ec63f2d6b20c02b0a27a49312d36a98d050f7f25a60b071"),
        File("queries/test-00000-of-00001.parquet", 12751,
             sha256="efe5c0149ad2d38f3632c003bb7fb4c5c8f774ced7c63cc1899c5cb62482246a"),
        File("qrels/test-00000-of-00001.parquet", 3351,
             sha256="7e230007de2a290096eed73075a6b4dcd2b08e9c1e7a9b7ce3ce47490d312b24"),
    ), "MIT per MTEB; the FinanceBench open sample it is built from is CC BY-NC 4.0",
        "https://github.com/embeddings-benchmark/mteb"),
    "mteb-hc3finance": Source("hf", "mteb/HC3FinanceRetrieval", "f7674417d3552fd20e071762bff049137f17b075", (
        File("corpus/test-00000-of-00001.parquet", 255238,
             sha256="7c7e95a515df0a093751bffcb3b3fb8b5544f6f93cb7b06fbf653a57fd225b23"),
        File("queries/test-00000-of-00001.parquet", 22497,
             sha256="f21034e69ddc204d073e9e5c34a0d2172ac1e4f5d4bd9ad0c4237c8c52e8f8d6"),
        File("qrels/test-00000-of-00001.parquet", 6401,
             sha256="ddad72681d373aa3fc0993f2f4699fcff2f21382d4f1791da9e55f6042570ca5"),
    ), "Apache 2.0 per MTEB; HC3 itself is CC BY-SA 4.0", "https://github.com/embeddings-benchmark/mteb"),
    "finder": Source("hf", "Linq-AI-Research/FinDER", "c4c1b6454aef7f0bb1c37235c7f52ce644642da0", (
        File("data/train-00000-of-00001.parquet", 13097307,
             sha256="213395beb38a075dcc7b23f8e213ccbd2768df0f5c615479c33e10ce8cc267f1"),
        File("10-k.zip", 142455472, sha256="4e1bff2b5e37ba3429d3ddb8a15d447c7903d4fafd59a4efdbefba08a2036aa0"),
    ), "CC BY-NC 4.0", "https://arxiv.org/abs/2504.15800"),
    "docfinqa": Source("hf", "kensho/DocFinQA", "64ebaff62f692495bcc182f45cf9a9606251b19b", (
        File("train.json", 3624998065, sha256="ab59345df17638ebd59402adeab07b0768563a670cfb3538aea97cfdefb93f31"),
        File("dev.json", 496285887, sha256="f8b69c455c6772320caf42544eaf802fbabdc716fecd12c938356fbe0635deb9"),
        File("test.json", 581393499, sha256="0ebf95ccc719e72f45333e256928c90e8fa7a9a81f226dcb38ad7b3a48a3ff42"),
    ), "MIT on Hugging Face; CC BY-NC-SA 4.0 on arXiv (conflict, both recorded)", "https://arxiv.org/abs/2401.06915"),
    "finqa": Source("github", "czyssrs/FinQA", "0f16e2867befa6840783e58be38c9efb9229d742", (
        File("dataset/train.json", 78216616, git_sha1="a6c2c5a60f9abe3fba5a793cc4d9e1dee2e09209"),
        File("dataset/dev.json", 10954658, git_sha1="970f239f591c782b17df420c0d343b780737f3da"),
        File("dataset/test.json", 14395143, git_sha1="59958c7c3bb3b21f4dff6bc912a0fe0ae710aee0"),
    ), "MIT", "https://github.com/czyssrs/FinQA"),
    # The PDFs are added at fetch time from the Git tree of the same commit (financebench.fetch_pdfs).
    "financebench": Source("github", "patronus-ai/financebench", "cc39aeb4afdf33909ee1412188bf89035950c2eb", (
        File("data/financebench_open_source.jsonl", 929848, git_sha1="4aef1d43a443474ba193f158f2baf70550ff528d"),
        File("data/financebench_document_information.jsonl", 88781,
             git_sha1="decdfa948630f289d05cc0048417b3b9107cfb9f"),
    ), "CC BY-NC 4.0 (Hugging Face card); the GitHub repository states no license",
        "https://github.com/patronus-ai/financebench"),
}


@dataclass(frozen=True)
class Dataset:
    name: str
    sources: tuple
    kind: str          # "spans" (character-span gold), "search" (graded document relevance), "check"
    domain: str
    license: str
    use: str           # what we may do with it
    splits: tuple = ("dev", "test")
    notes: dict = field(default_factory=dict)


NONCOMMERCIAL = "score and publish scores; never train shipped models on it"
COMMERCIAL = "score, publish scores, and train (with attribution)"
SEARCH = "score and publish scores; not used for training"

DATASETS = {d.name: d for d in (
    Dataset("hotpotqa", ("hotpot_qa", "mteb-hotpotqa"), "spans", "general", "CC BY-SA 4.0", COMMERCIAL),
    Dataset("multihoprag", ("multihoprag",), "spans", "general", "ODC-BY", COMMERCIAL),
    Dataset("beir-nq", ("mteb-nq",), "search", "general", "CC BY-SA 3.0", SEARCH, ("test",)),
    Dataset("beir-hotpotqa", ("mteb-hotpotqa",), "search", "general", "CC BY-SA 4.0", SEARCH, ("dev", "test")),
    Dataset("finder", ("finder",), "spans", "finance", "CC BY-NC 4.0", NONCOMMERCIAL),
    Dataset("docfinqa", ("docfinqa", "finqa"), "spans", "finance", "MIT (HF) / CC BY-NC-SA 4.0 (arXiv)",
            NONCOMMERCIAL + " (the stricter of the two licenses applies)"),
    Dataset("fiqa", ("mteb-fiqa",), "search", "finance", "not stated (BEIR mirror: CC BY-SA 4.0)",
            NONCOMMERCIAL + " (license unclear)", ("dev", "test")),
    Dataset("mteb-finqa", ("mteb-finqa",), "search", "finance", "MIT", SEARCH, ("test",)),
    Dataset("mteb-financebench", ("mteb-financebench",), "search", "finance", "MIT (MTEB) / CC BY-NC 4.0 (source)",
            NONCOMMERCIAL, ("test",)),
    Dataset("mteb-hc3finance", ("mteb-hc3finance",), "search", "finance", "Apache 2.0 (MTEB) / CC BY-SA 4.0 (HC3)",
            SEARCH, ("test",)),
    Dataset("financebench", ("financebench",), "check", "finance", "CC BY-NC 4.0", NONCOMMERCIAL + "; sanity check only",
            ("check",)),
)}
