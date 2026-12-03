"""Stage `lhotse` (venv python, CPU, SYNTHETIC audio): thin wrapper around g12_lhotse_checks.run (independent guards with declared dependencies).
usage: g12_stage_lhotse.py OUT.json EXEC_ID WORKDIR PREP_SRC_DIR BPE_MODEL"""
import os, sys

def main():
    out, exec_id, work, prep_src, bpe = sys.argv[1:6]
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, prep_src)
    from g12_common import Report
    R = Report("lhotse", exec_id, "SYNTHETIC_PREFLIGHT", out)
    try:
        import g12_lhotse_checks as K
        from prep_v2 import flac_shards as F, features as FT
        K.run(R, work, FT, F, bpe)
    except Exception as e:
        import traceback; R.add("L.setup", False, "EXCEPTION %r | %s" % (e, traceback.format_exc()[-600:]))
    R.finalize()

if __name__ == "__main__":
    main()
