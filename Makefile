CXX      := g++
CXXFLAGS := -O3 -std=c++17 -Wall -Wextra -Werror -fopenmp -shared -fPIC

ENGINES := \
	lp2_attack/libstage_al.so \
	lp2_attack/libstage_ba.so \
	lp2_attack/libstage_bb.so \
	lp2_attack/libstage_bc.so \
	lp2_attack/libstage_bd.so \
	lp2_attack/libstage_bg.so \
	lp2_attack/libstage_ca.so \
	lp2_attack/libstage_cb.so \
	lp2_attack/libstage_cc.so \
	lp2_attack/libstage_cd.so \
	lp2_attack/libstage_ce.so \
	lp2_attack/libstage_cf.so

.PHONY: all clean test test-r1 test-r2 test-r3 report report-r3

all: $(ENGINES)

lp2_attack/libstage_%.so: lp2_attack/stage_%_engine.cpp
	$(CXX) $(CXXFLAGS) -o $@ $<

test: test-r1 test-r2 test-r3

test-r1:
	python3 -m unittest discover -s tests/round1 -p 'contract_t*.py' -v

test-r2: all
	python3 -m unittest discover -s tests/round2 -p 'test_*.py' -v

test-r3: all
	python3 -m unittest discover -s tests/round3 -p 'test_*.py' -v

report:
	python3 -m lp2_attack.run_round2 --report-only --output /tmp/round2_summary_check.json
	@echo "Generated /tmp/round2_summary_check.json"

report-r3:
	python3 -m lp2_attack.run_round3 --report-only --output /tmp/round3_summary_check.json
	@echo "Generated /tmp/round3_summary_check.json"

clean:
	rm -f $(ENGINES)
