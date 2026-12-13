import Init
set_option maxHeartbeats 0
set_option maxRecDepth 8192
namespace PRISM
-- Kronecker dot certificates. Base 64 exceeds every 48-bit inner product.
def checkRow (v goal : Nat) : Nat → Bool
  | 0 => true
  | n+1 => (v % 2 == goal % 2) && checkRow (v / (2^288)) (goal / 2) n
def inverse16 (d : Nat) : List Nat → Nat → Bool
  | [], g => g == 65536
  | r :: rs, g => checkRow ((r*d) / (2^282)) g 16 && inverse16 d rs (2*g)
theorem andOK {a b : Bool} (ha : a = true) (hb : b = true) : (a && b) = true := by rw [ha,hb]; rfl
def bitAt (r p : Nat) := (r / 2^p)%2
def reserve (i : Nat) : Nat := if i=0 then 570 else if i=1 then 65280 else 255
def minor (a b p q mode : Nat) : Bool :=
  (p < 48) && (q < 48) && (bitAt (reserve mode) (p%16) == 1) &&
  (bitAt (reserve mode) (q%16) == 1) &&
  (((bitAt a p)*(bitAt b q)+(bitAt a q)*(bitAt b p))%2 == 1)
def singleton (a p mode : Nat) : Bool :=
  (p < 32) && (bitAt (reserve mode) (p%16) == 1) && (bitAt a p == 1)
def residual0 : Bool :=
  ((0 < 13) && (14 < 15625) && singleton 1216675876 5 0 && singleton 1216675876 27 1 && singleton 1216675876 2 2) &&
  ((14 < 52) && (53 < 15625) && singleton 2315527384 3 0 && singleton 2315527384 10 1 && singleton 2315527384 3 2) &&
  ((53 < 213) && (214 < 15625) && singleton 1384185984 25 0 && singleton 1384185984 25 1 && singleton 1384185984 7 2) &&
  ((214 < 262) && (263 < 15625) && singleton 336068994 1 0 && singleton 336068994 8 1 && singleton 336068994 1 2) &&
  ((263 < 481) && (482 < 15625) && singleton 1073746218 1 0 && singleton 1073746218 8 1 && singleton 1073746218 1 2) &&
  ((482 < 578) && (579 < 15625) && singleton 1344290848 5 0 && singleton 1344290848 14 1 && singleton 1344290848 5 2) &&
  ((579 < 798) && (799 < 15625) && singleton 2147517768 3 0 && singleton 2147517768 8 1 && singleton 2147517768 3 2) &&
  ((799 < 996) && (997 < 15625) && singleton 2181079322 1 0 && singleton 2181079322 8 1 && singleton 2181079322 1 2) &&
  ((997 < 1111) && (1112 < 15625) && singleton 1082138832 4 0 && singleton 1082138832 13 1 && singleton 1082138832 4 2) &&
  ((1112 < 1182) && (1183 < 15625) && singleton 1073776982 1 0 && singleton 1073776982 8 1 && singleton 1073776982 1 2) &&
  ((1183 < 1246) && (1247 < 15625) && singleton 2147516738 1 0 && singleton 2147516738 8 1 && singleton 2147516738 1 2) &&
  ((1247 < 1248) && (1249 < 15625) && singleton 33572026 1 0 && singleton 33572026 10 1 && singleton 33572026 1 2) &&
  ((1249 < 1256) && (1257 < 15625) && singleton 756031568 4 0 && singleton 756031568 13 1 && singleton 756031568 4 2) &&
  ((1257 < 1265) && (1266 < 15625) && singleton 838893890 1 0 && singleton 838893890 8 1 && singleton 838893890 1 2) &&
  ((1266 < 1405) && (1406 < 15625) && singleton 1745885246 1 0 && singleton 1745885246 11 1 && singleton 1745885246 1 2) &&
  ((1406 < 1563) && (1565 < 15625) && minor 3414245512 13194612834304 3 17 0 && minor 3414245512 13194612834304 14 26 1 && minor 3414245512 13194612834304 3 17 2)
theorem tresidual0 : residual0 = true := by decide +kernel
def residual16 : Bool :=
  ((1565 < 1600) && (1601 < 15625) && singleton 672143422 1 0 && singleton 672143422 11 1 && singleton 672143422 1 2) &&
  ((1601 < 1625) && (1626 < 15625) && singleton 705691910 1 0 && singleton 705691910 8 1 && singleton 705691910 1 2) &&
  ((1626 < 1657) && (1658 < 15625) && singleton 84017685 4 0 && singleton 84017685 9 1 && singleton 84017685 0 2) &&
  ((1658 < 1832) && (1833 < 15625) && singleton 1344275498 1 0 && singleton 1344275498 10 1 && singleton 1344275498 1 2) &&
  ((1833 < 1886) && (1887 < 15625) && singleton 2499973482 1 0 && singleton 2499973482 8 1 && singleton 2499973482 1 2) &&
  ((1887 < 2014) && (2015 < 15625) && singleton 84018314 1 0 && singleton 84018314 10 1 && singleton 84018314 1 2) &&
  ((2015 < 2019) && (2020 < 15625) && singleton 1384185984 25 0 && singleton 1384185984 25 1 && singleton 1384185984 7 2) &&
  ((2020 < 2058) && (2059 < 15625) && singleton 2147508464 4 0 && singleton 2147508464 13 1 && singleton 2147508464 4 2) &&
  ((2059 < 2064) && (2065 < 15625) && singleton 2281735242 1 0 && singleton 2281735242 10 1 && singleton 2281735242 1 2) &&
  ((2065 < 2198) && (2199 < 15625) && singleton 1082130722 1 0 && singleton 1082130722 8 1 && singleton 1082130722 1 2) &&
  ((2199 < 2230) && (2231 < 15625) && singleton 168034821 9 0 && singleton 168034821 9 1 && singleton 168034821 0 2) &&
  ((2231 < 2325) && (2326 < 15625) && singleton 1344276500 4 0 && singleton 1344276500 11 1 && singleton 1344276500 2 2) &&
  ((2326 < 2417) && (2418 < 15625) && singleton 84019220 4 0 && singleton 84019220 11 1 && singleton 84019220 2 2) &&
  ((2418 < 2439) && (2440 < 15625) && singleton 2755661992 3 0 && singleton 2755661992 12 1 && singleton 2755661992 3 2) &&
  ((2440 < 2505) && (2506 < 15625) && singleton 1073750613 4 0 && singleton 1073750613 9 1 && singleton 1073750613 0 2) &&
  ((2506 < 2518) && (2519 < 15625) && singleton 2688565408 5 0 && singleton 2688565408 14 1 && singleton 2688565408 5 2)
theorem tresidual16 : residual16 = true := by decide +kernel
def residual32 : Bool :=
  ((2519 < 2616) && (2617 < 15625) && singleton 2722119840 5 0 && singleton 2722119840 14 1 && singleton 2722119840 5 2) &&
  ((2617 < 2635) && (2636 < 15625) && singleton 1344278696 3 0 && singleton 1344278696 12 1 && singleton 1344278696 3 2) &&
  ((2636 < 2746) && (2747 < 15625) && singleton 672139284 4 0 && singleton 672139284 11 1 && singleton 672139284 2 2) &&
  ((2747 < 2748) && (2749 < 15625) && singleton 1115750528 25 0 && singleton 1115750528 25 1 && singleton 1115750528 7 2) &&
  ((2749 < 2778) && (2779 < 15625) && singleton 672137813 4 0 && singleton 672137813 9 1 && singleton 672137813 0 2) &&
  ((2779 < 3044) && (3045 < 15625) && singleton 2147492445 3 0 && singleton 2147492445 9 1 && singleton 2147492445 0 2) &&
  ((3045 < 3102) && (3103 < 15625) && singleton 1090552130 1 0 && singleton 1090552130 8 1 && singleton 1090552130 1 2) &&
  ((3103 < 3152) && (3153 < 15625) && singleton 1073762440 3 0 && singleton 1073762440 12 1 && singleton 1073762440 3 2) &&
  ((3153 < 3200) && (3201 < 15625) && singleton 318800194 1 0 && singleton 318800194 8 1 && singleton 318800194 1 2) &&
  ((3201 < 3288) && (3289 < 15625) && singleton 268453034 1 0 && singleton 268453034 10 1 && singleton 268453034 1 2) &&
  ((3289 < 3316) && (3317 < 15625) && minor 536903938 1082134568 1 3 0 && minor 536903938 1082134568 8 12 1 && minor 536903938 1082134568 1 3 2) &&
  ((3317 < 3404) && (3405 < 15625) && singleton 168035111 1 0 && singleton 168035111 8 1 && singleton 168035111 0 2) &&
  ((3405 < 3452) && (3453 < 15625) && singleton 336069642 1 0 && singleton 336069642 10 1 && singleton 336069642 1 2) &&
  ((3453 < 3565) && (3566 < 15625) && singleton 1250164768 5 0 && singleton 1250164768 25 1 && singleton 1250164768 5 2) &&
  ((3566 < 3570) && (3571 < 15625) && singleton 84050242 1 0 && singleton 84050242 8 1 && singleton 84050242 1 2) &&
  ((3571 < 3609) && (3610 < 15625) && singleton 1073774914 1 0 && singleton 1073774914 8 1 && singleton 1073774914 1 2)
theorem tresidual32 : residual32 = true := by decide +kernel
def residual48 : Bool :=
  ((3610 < 3666) && (3667 < 15625) && singleton 1073759402 1 0 && singleton 1073759402 10 1 && singleton 1073759402 1 2) &&
  ((3667 < 3752) && (3753 < 15625) && singleton 3397649031 1 0 && singleton 3397649031 9 1 && singleton 3397649031 0 2) &&
  ((3753 < 3816) && (3817 < 15625) && singleton 84017410 1 0 && singleton 84017410 8 1 && singleton 84017410 1 2) &&
  ((3817 < 3850) && (3851 < 15625) && singleton 739377154 1 0 && singleton 739377154 26 1 && singleton 739377154 1 2) &&
  ((3851 < 3874) && (3875 < 15625) && singleton 369623298 1 0 && singleton 369623298 8 1 && singleton 369623298 1 2) &&
  ((3875 < 3902) && (3903 < 15625) && singleton 167775262 1 0 && singleton 167775262 10 1 && singleton 167775262 1 2) &&
  ((3903 < 4097) && (4098 < 15625) && singleton 1115750536 3 0 && singleton 1115750536 25 1 && singleton 1115750536 3 2) &&
  ((4098 < 4117) && (4118 < 15625) && singleton 2147501226 1 0 && singleton 2147501226 10 1 && singleton 2147501226 1 2) &&
  ((4118 < 4133) && (4134 < 15625) && singleton 3895985162 1 0 && singleton 3895985162 10 1 && singleton 3895985162 1 2) &&
  ((4134 < 4166) && (4167 < 15625) && singleton 1250230400 25 0 && singleton 1250230400 25 1 && singleton 1250230400 7 2) &&
  ((4167 < 4199) && (4200 < 15625) && singleton 1115751579 1 0 && singleton 1115751579 10 1 && singleton 1115751579 0 2) &&
  ((4200 < 4216) && (4217 < 15625) && singleton 2772566144 17 0 && singleton 2772566144 24 1 && singleton 2772566144 7 2) &&
  ((4217 < 4229) && (4230 < 15625) && singleton 2315520020 4 0 && singleton 2315520020 11 1 && singleton 2315520020 2 2) &&
  ((4230 < 4389) && (4390 < 15625) && singleton 33640584 3 0 && singleton 33640584 12 1 && singleton 33640584 3 2) &&
  ((4390 < 4438) && (4439 < 15625) && singleton 1082134696 3 0 && singleton 1082134696 12 1 && singleton 1082134696 3 2) &&
  ((4439 < 4451) && (4452 < 15625) && singleton 1451819144 3 0 && singleton 1451819144 25 1 && singleton 1451819144 3 2)
theorem tresidual48 : residual48 = true := by decide +kernel
def residual64 : Bool :=
  ((4452 < 4467) && (4468 < 15625) && singleton 1241793189 5 0 && singleton 1241793189 9 1 && singleton 1241793189 0 2) &&
  ((4468 < 4536) && (4537 < 15625) && singleton 3397460080 4 0 && singleton 3397460080 13 1 && singleton 3397460080 4 2) &&
  ((4537 < 4560) && (4561 < 15625) && singleton 2705329182 1 0 && singleton 2705329182 10 1 && singleton 2705329182 1 2) &&
  ((4561 < 4731) && (4732 < 15625) && singleton 705694750 1 0 && singleton 705694750 10 1 && singleton 705694750 1 2) &&
  ((4732 < 4830) && (4831 < 15625) && singleton 1745883176 3 0 && singleton 1745883176 12 1 && singleton 1745883176 3 2) &&
  ((4831 < 4893) && (4894 < 15625) && singleton 336069125 9 0 && singleton 336069125 9 1 && singleton 336069125 0 2) &&
  ((4894 < 5013) && (5014 < 15625) && singleton 4032856400 4 0 && singleton 4032856400 8 1 && singleton 4032856400 4 2) &&
  ((5014 < 5019) && (5020 < 15625) && singleton 336077008 4 0 && singleton 336077008 13 1 && singleton 336077008 4 2) &&
  ((5020 < 5022) && (5023 < 15625) && singleton 805343611 1 0 && singleton 805343611 8 1 && singleton 805343611 0 2) &&
  ((5023 < 5025) && (5026 < 15625) && singleton 2819627132 3 0 && singleton 2819627132 11 1 && singleton 2819627132 2 2) &&
  ((5026 < 5146) && (5147 < 15625) && singleton 1745880074 1 0 && singleton 1745880074 10 1 && singleton 1745880074 1 2) &&
  ((5147 < 5222) && (5223 < 15625) && singleton 1241784386 1 0 && singleton 1241784386 13 1 && singleton 1241784386 1 2) &&
  ((5223 < 5251) && (5252 < 15625) && singleton 2147516674 1 0 && singleton 2147516674 8 1 && singleton 2147516674 1 2) &&
  ((5252 < 5269) && (5270 < 15625) && singleton 1384185872 4 0 && singleton 1384185872 25 1 && singleton 1384185872 4 2) &&
  ((5270 < 5363) && (5364 < 15625) && singleton 1386284040 3 0 && singleton 1386284040 10 1 && singleton 1386284040 3 2) &&
  ((5364 < 5422) && (5423 < 15625) && singleton 2618065218 1 0 && singleton 2618065218 8 1 && singleton 2618065218 1 2)
theorem tresidual64 : residual64 = true := by decide +kernel
def residual80 : Bool :=
  ((5423 < 5600) && (5602 < 15625) && minor 336069125 70369032142848 9 17 0 && minor 336069125 70369032142848 9 24 1 && minor 336069125 70369032142848 0 17 2) &&
  ((5602 < 5738) && (5739 < 15625) && singleton 2755660054 1 0 && singleton 2755660054 8 1 && singleton 2755660054 1 2) &&
  ((5739 < 5800) && (5801 < 15625) && singleton 1249968194 1 0 && singleton 1249968194 25 1 && singleton 1249968194 1 2) &&
  ((5801 < 5818) && (5819 < 15625) && singleton 1115750464 25 0 && singleton 1115750464 25 1 && singleton 1115750464 6 2) &&
  ((5819 < 5918) && (5919 < 15625) && singleton 2147516742 1 0 && singleton 2147516742 8 1 && singleton 2147516742 1 2) &&
  ((5919 < 5998) && (5999 < 15625) && singleton 1082136765 3 0 && singleton 1082136765 11 1 && singleton 1082136765 0 2) &&
  ((5999 < 6062) && (6063 < 15625) && singleton 134227034 1 0 && singleton 134227034 10 1 && singleton 134227034 1 2) &&
  ((6063 < 6148) && (6149 < 15625) && singleton 1115750528 25 0 && singleton 1115750528 25 1 && singleton 1115750528 7 2) &&
  ((6149 < 6174) && (6175 < 15625) && singleton 2147516867 1 0 && singleton 2147516867 8 1 && singleton 2147516867 0 2) &&
  ((6175 < 6230) && (6231 < 15625) && singleton 1745895584 5 0 && singleton 1745895584 14 1 && singleton 1745895584 5 2) &&
  ((6231 < 6350) && (6351 < 15625) && singleton 672139285 4 0 && singleton 672139285 11 1 && singleton 672139285 0 2) &&
  ((6351 < 6553) && (6554 < 15625) && singleton 672137538 1 0 && singleton 672137538 8 1 && singleton 672137538 1 2) &&
  ((6554 < 6747) && (6748 < 15625) && singleton 1428291616 5 0 && singleton 1428291616 24 1 && singleton 1428291616 5 2) &&
  ((6748 < 6876) && (6877 < 15625) && singleton 1115750528 25 0 && singleton 1115750528 25 1 && singleton 1115750528 7 2) &&
  ((6877 < 6893) && (6894 < 15625) && singleton 3288367430 1 0 && singleton 3288367430 8 1 && singleton 3288367430 1 2) &&
  ((6894 < 6922) && (6923 < 15625) && singleton 2688557264 4 0 && singleton 2688557264 13 1 && singleton 2688557264 4 2)
theorem tresidual80 : residual80 = true := by decide +kernel
def residual96 : Bool :=
  ((6923 < 6935) && (6936 < 15625) && singleton 672137733 9 0 && singleton 672137733 9 1 && singleton 672137733 0 2) &&
  ((6936 < 6942) && (6943 < 15625) && singleton 1140883778 1 0 && singleton 1140883778 8 1 && singleton 1140883778 1 2) &&
  ((6943 < 7006) && (7007 < 15625) && singleton 168067394 1 0 && singleton 168067394 8 1 && singleton 168067394 1 2) &&
  ((7007 < 7080) && (7081 < 15625) && singleton 336072744 3 0 && singleton 336072744 12 1 && singleton 336072744 3 2) &&
  ((7081 < 7103) && (7104 < 15625) && singleton 2772566144 17 0 && singleton 2772566144 24 1 && singleton 2772566144 7 2) &&
  ((7104 < 7109) && (7110 < 15625) && singleton 168035338 1 0 && singleton 168035338 10 1 && singleton 168035338 1 2) &&
  ((7110 < 7130) && (7131 < 15625) && singleton 672137733 9 0 && singleton 672137733 9 1 && singleton 672137733 0 2) &&
  ((7131 < 7195) && (7196 < 15625) && singleton 168050986 1 0 && singleton 168050986 8 1 && singleton 168050986 1 2) &&
  ((7196 < 7304) && (7305 < 15625) && singleton 168039458 1 0 && singleton 168039458 10 1 && singleton 168039458 1 2) &&
  ((7305 < 7361) && (7362 < 15625) && singleton 1619001989 9 0 && singleton 1619001989 9 1 && singleton 1619001989 0 2) &&
  ((7362 < 7364) && (7365 < 15625) && minor 33557534 1250164864 1 25 0 && minor 33557534 1250164864 10 25 1 && minor 33557534 1250164864 1 7 2) &&
  ((7365 < 7394) && (7395 < 15625) && singleton 2688565281 5 0 && singleton 2688565281 14 1 && singleton 2688565281 0 2) &&
  ((7395 < 7414) && (7415 < 15625) && singleton 2483553290 1 0 && singleton 2483553290 10 1 && singleton 2483553290 1 2) &&
  ((7415 < 7423) && (7424 < 15625) && singleton 1787888205 3 0 && singleton 1787888205 9 1 && singleton 1787888205 0 2) &&
  ((7424 < 7595) && (7596 < 15625) && singleton 1073774930 1 0 && singleton 1073774930 8 1 && singleton 1073774930 1 2) &&
  ((7596 < 7608) && (7609 < 15625) && singleton 4032824328 3 0 && singleton 4032824328 10 1 && singleton 4032824328 3 2)
theorem tresidual96 : residual96 = true := by decide +kernel
def residual112 : Bool :=
  ((7609 < 7618) && (7619 < 15625) && singleton 84021288 3 0 && singleton 84021288 12 1 && singleton 84021288 3 2) &&
  ((7619 < 7666) && (7667 < 15625) && singleton 168038440 3 0 && singleton 168038440 12 1 && singleton 168038440 3 2) &&
  ((7667 < 7686) && (7687 < 15625) && singleton 504102913 19 0 && singleton 504102913 25 1 && singleton 504102913 0 2) &&
  ((7687 < 7738) && (7739 < 15625) && singleton 168034837 4 0 && singleton 168034837 9 1 && singleton 168034837 0 2) &&
  ((7739 < 7774) && (7775 < 15625) && singleton 2231533906 1 0 && singleton 2231533906 8 1 && singleton 2231533906 1 2) &&
  ((7775 < 7805) && (7806 < 15625) && singleton 1224775152 4 0 && singleton 1224775152 8 1 && singleton 1224775152 4 2) &&
  ((7806 < 8110) && (8111 < 15625) && singleton 1073751130 1 0 && singleton 1073751130 10 1 && singleton 1073751130 1 2) &&
  ((8111 < 8122) && (8123 < 15625) && singleton 1754267776 20 0 && singleton 1754267776 27 1 && singleton 1754267776 7 2) &&
  ((8123 < 8144) && (8145 < 15625) && singleton 252051488 5 0 && singleton 252051488 24 1 && singleton 252051488 5 2) &&
  ((8145 < 8213) && (8214 < 15625) && singleton 134235306 1 0 && singleton 134235306 10 1 && singleton 134235306 1 2) &&
  ((8214 < 8281) && (8282 < 15625) && singleton 872962204 3 0 && singleton 872962204 11 1 && singleton 872962204 2 2) &&
  ((8282 < 8291) && (8292 < 15625) && singleton 1082131466 1 0 && singleton 1082131466 10 1 && singleton 1082131466 1 2) &&
  ((8292 < 8669) && (8671 < 15625) && minor 672138250 140739656941568 1 17 0 && minor 672138250 140739656941568 10 24 1 && minor 672138250 140739656941568 1 17 2) &&
  ((8671 < 8682) && (8683 < 15625) && singleton 1115750432 5 0 && singleton 1115750432 25 1 && singleton 1115750432 5 2) &&
  ((8683 < 8818) && (8819 < 15625) && singleton 2147488866 1 0 && singleton 2147488866 10 1 && singleton 2147488866 1 2) &&
  ((8819 < 8909) && (8910 < 15625) && singleton 2772566048 5 0 && singleton 2772566048 24 1 && singleton 2772566048 5 2)
theorem tresidual112 : residual112 = true := by decide +kernel
def residual128 : Bool :=
  ((8910 < 8999) && (9000 < 15625) && singleton 1673627068 3 0 && singleton 1673627068 8 1 && singleton 1673627068 2 2) &&
  ((9000 < 9054) && (9055 < 15625) && singleton 33587522 1 0 && singleton 33587522 8 1 && singleton 33587522 1 2) &&
  ((9055 < 9056) && (9057 < 15625) && singleton 42008704 25 0 && singleton 42008704 25 1 && singleton 42008704 7 2) &&
  ((9057 < 9170) && (9171 < 15625) && singleton 1250164800 25 0 && singleton 1250164800 25 1 && singleton 1250164800 6 2) &&
  ((9171 < 9212) && (9213 < 15625) && singleton 1115685962 1 0 && singleton 1115685962 10 1 && singleton 1115685962 1 2) &&
  ((9213 < 9220) && (9221 < 15625) && singleton 1887765013 4 0 && singleton 1887765013 9 1 && singleton 1887765013 0 2) &&
  ((9221 < 9237) && (9238 < 15625) && singleton 33587520 25 0 && singleton 33587520 8 1 && singleton 33587520 6 2) &&
  ((9238 < 9286) && (9287 < 15625) && singleton 570459593 3 0 && singleton 570459593 8 1 && singleton 570459593 0 2) &&
  ((9287 < 9329) && (9330 < 15625) && singleton 2147492952 3 0 && singleton 2147492952 10 1 && singleton 2147492952 3 2) &&
  ((9330 < 9374) && (9375 < 15625) && singleton 1073776982 1 0 && singleton 1073776982 8 1 && singleton 1073776982 1 2) &&
  ((9375 < 9470) && (9471 < 15625) && singleton 168038440 3 0 && singleton 168038440 12 1 && singleton 168038440 3 2) &&
  ((9471 < 9597) && (9598 < 15625) && singleton 940575251 1 0 && singleton 940575251 9 1 && singleton 940575251 0 2) &&
  ((9598 < 9608) && (9609 < 15625) && singleton 1199784096 5 0 && singleton 1199784096 14 1 && singleton 1199784096 5 2) &&
  ((9609 < 9694) && (9695 < 15625) && singleton 1073774914 1 0 && singleton 1073774914 8 1 && singleton 1073774914 1 2) &&
  ((9695 < 9697) && (9698 < 15625) && singleton 1157632298 1 0 && singleton 1157632298 8 1 && singleton 1157632298 1 2) &&
  ((9698 < 9746) && (9747 < 15625) && singleton 1418199041 19 0 && singleton 1418199041 26 1 && singleton 1418199041 0 2)
theorem tresidual128 : residual128 = true := by decide +kernel
def residual144 : Bool :=
  ((9747 < 9786) && (9788 < 15625) && minor 1115750466 2753107853312 1 25 0 && minor 1115750466 2753107853312 25 30 1 && minor 1115750466 2753107853312 1 18 2) &&
  ((9788 < 9814) && (9815 < 15625) && singleton 1428291648 17 0 && singleton 1428291648 24 1 && singleton 1428291648 6 2) &&
  ((9815 < 9938) && (9939 < 15625) && singleton 33555215 1 0 && singleton 33555215 8 1 && singleton 33555215 0 2) &&
  ((9939 < 9982) && (9983 < 15625) && singleton 1300709536 5 0 && singleton 1300709536 14 1 && singleton 1300709536 5 2) &&
  ((9983 < 10158) && (10159 < 15625) && singleton 672146523 1 0 && singleton 672146523 10 1 && singleton 672146523 0 2) &&
  ((10159 < 10322) && (10323 < 15625) && singleton 3225437418 1 0 && singleton 3225437418 10 1 && singleton 3225437418 1 2) &&
  ((10323 < 10344) && (10345 < 15625) && singleton 756154626 1 0 && singleton 756154626 8 1 && singleton 756154626 1 2) &&
  ((10345 < 10355) && (10356 < 15625) && singleton 704905733 9 0 && singleton 704905733 9 1 && singleton 704905733 0 2) &&
  ((10356 < 10363) && (10364 < 15625) && singleton 3765076036 17 0 && singleton 3765076036 15 1 && singleton 3765076036 2 2) &&
  ((10364 < 10681) && (10682 < 15625) && singleton 822739978 1 0 && singleton 822739978 10 1 && singleton 822739978 1 2) &&
  ((10682 < 10684) && (10685 < 15625) && singleton 84017685 4 0 && singleton 84017685 9 1 && singleton 84017685 0 2) &&
  ((10685 < 10856) && (10857 < 15625) && singleton 84017410 1 0 && singleton 84017410 8 1 && singleton 84017410 1 2) &&
  ((10857 < 10976) && (10977 < 15625) && singleton 1250164768 5 0 && singleton 1250164768 25 1 && singleton 1250164768 5 2) &&
  ((10977 < 10987) && (10988 < 15625) && singleton 268444762 1 0 && singleton 268444762 10 1 && singleton 268444762 1 2) &&
  ((10988 < 11049) && (11050 < 15625) && singleton 1115750530 1 0 && singleton 1115750530 25 1 && singleton 1115750530 1 2) &&
  ((11050 < 11127) && (11128 < 15625) && singleton 3024621578 1 0 && singleton 3024621578 12 1 && singleton 3024621578 1 2)
theorem tresidual144 : residual144 = true := by decide +kernel
def residual160 : Bool :=
  ((11128 < 11159) && (11160 < 15625) && singleton 672141865 3 0 && singleton 672141865 9 1 && singleton 672141865 0 2) &&
  ((11160 < 11236) && (11237 < 15625) && singleton 1115750560 5 0 && singleton 1115750560 25 1 && singleton 1115750560 5 2) &&
  ((11237 < 11255) && (11256 < 15625) && singleton 739253558 1 0 && singleton 739253558 8 1 && singleton 739253558 1 2) &&
  ((11256 < 11274) && (11275 < 15625) && singleton 168054920 3 0 && singleton 168054920 12 1 && singleton 168054920 3 2) &&
  ((11275 < 11306) && (11307 < 15625) && singleton 1249968256 25 0 && singleton 1249968256 25 1 && singleton 1249968256 7 2) &&
  ((11307 < 11314) && (11315 < 15625) && singleton 2688553000 3 0 && singleton 2688553000 12 1 && singleton 2688553000 3 2) &&
  ((11315 < 11388) && (11389 < 15625) && singleton 336069642 1 0 && singleton 336069642 10 1 && singleton 336069642 1 2) &&
  ((11389 < 11477) && (11478 < 15625) && singleton 504102913 19 0 && singleton 504102913 25 1 && singleton 504102913 0 2) &&
  ((11478 < 11571) && (11572 < 15625) && singleton 336069642 1 0 && singleton 336069642 10 1 && singleton 336069642 1 2) &&
  ((11572 < 11614) && (11615 < 15625) && singleton 2550169922 1 0 && singleton 2550169922 8 1 && singleton 2550169922 1 2) &&
  ((11615 < 11745) && (11746 < 15625) && singleton 2147488042 1 0 && singleton 2147488042 8 1 && singleton 2147488042 1 2) &&
  ((11746 < 11954) && (11955 < 15625) && singleton 1008205888 19 0 && singleton 1008205888 26 1 && singleton 1008205888 6 2) &&
  ((11955 < 11978) && (11979 < 15625) && singleton 4116840512 17 0 && singleton 4116840512 24 1 && singleton 4116840512 6 2) &&
  ((11979 < 12134) && (12135 < 15625) && singleton 84019220 4 0 && singleton 84019220 11 1 && singleton 84019220 2 2) &&
  ((12135 < 12294) && (12295 < 15625) && singleton 1115750484 4 0 && singleton 1115750484 25 1 && singleton 1115750484 2 2) &&
  ((12295 < 12342) && (12343 < 15625) && singleton 1241776645 9 0 && singleton 1241776645 9 1 && singleton 1241776645 0 2)
theorem tresidual160 : residual160 = true := by decide +kernel
def residual176 : Bool :=
  ((12343 < 12472) && (12473 < 15625) && singleton 1199767592 3 0 && singleton 1199767592 24 1 && singleton 1199767592 3 2) &&
  ((12473 < 12520) && (12521 < 15625) && singleton 2772566282 1 0 && singleton 2772566282 8 1 && singleton 2772566282 1 2) &&
  ((12521 < 12609) && (12610 < 15625) && singleton 1115750528 25 0 && singleton 1115750528 25 1 && singleton 1115750528 7 2) &&
  ((12610 < 12708) && (12709 < 15625) && singleton 168035338 1 0 && singleton 168035338 10 1 && singleton 168035338 1 2) &&
  ((12709 < 12782) && (12783 < 15625) && singleton 1250164737 25 0 && singleton 1250164737 25 1 && singleton 1250164737 0 2) &&
  ((12783 < 12875) && (12876 < 15625) && singleton 1377833064 3 0 && singleton 1377833064 12 1 && singleton 1377833064 3 2) &&
  ((12876 < 13036) && (13037 < 15625) && singleton 84019222 1 0 && singleton 84019222 11 1 && singleton 84019222 1 2) &&
  ((13037 < 13051) && (13052 < 15625) && singleton 2147504264 3 0 && singleton 2147504264 12 1 && singleton 2147504264 3 2) &&
  ((13052 < 13138) && (13139 < 15625) && singleton 134235306 1 0 && singleton 134235306 10 1 && singleton 134235306 1 2) &&
  ((13139 < 13214) && (13215 < 15625) && singleton 1610645842 1 0 && singleton 1610645842 8 1 && singleton 1610645842 1 2) &&
  ((13215 < 13218) && (13219 < 15625) && singleton 755126408 3 0 && singleton 755126408 12 1 && singleton 755126408 3 2) &&
  ((13219 < 13248) && (13249 < 15625) && singleton 2688550966 1 0 && singleton 2688550966 11 1 && singleton 2688550966 1 2) &&
  ((13249 < 13568) && (13569 < 15625) && singleton 33562962 1 0 && singleton 33562962 8 1 && singleton 33562962 1 2) &&
  ((13569 < 13572) && (13573 < 15625) && singleton 504104980 4 0 && singleton 504104980 11 1 && singleton 504104980 2 2) &&
  ((13573 < 13809) && (13810 < 15625) && singleton 1342212438 1 0 && singleton 1342212438 8 1 && singleton 1342212438 1 2) &&
  ((13810 < 13843) && (13844 < 15625) && singleton 2688549122 1 0 && singleton 2688549122 8 1 && singleton 2688549122 1 2)
theorem tresidual176 : residual176 = true := by decide +kernel
def residual192 : Bool :=
  ((13844 < 13954) && (13955 < 15625) && singleton 1216350356 4 0 && singleton 1216350356 11 1 && singleton 1216350356 2 2) &&
  ((13955 < 13982) && (13983 < 15625) && singleton 3221258562 1 0 && singleton 3221258562 8 1 && singleton 3221258562 1 2) &&
  ((13983 < 14102) && (14103 < 15625) && singleton 3229647310 1 0 && singleton 3229647310 8 1 && singleton 3229647310 1 2) &&
  ((14103 < 14254) && (14255 < 15625) && singleton 1073751130 1 0 && singleton 1073751130 10 1 && singleton 1073751130 1 2) &&
  ((14255 < 14337) && (14338 < 15625) && singleton 1250241742 1 0 && singleton 1250241742 10 1 && singleton 1250241742 1 2) &&
  ((14338 < 14474) && (14475 < 15625) && singleton 1652621440 25 0 && singleton 1652621440 25 1 && singleton 1652621440 7 2) &&
  ((14475 < 14494) && (14495 < 15625) && singleton 335577418 1 0 && singleton 335577418 8 1 && singleton 335577418 1 2) &&
  ((14495 < 14588) && (14589 < 15625) && singleton 1250164864 25 0 && singleton 1250164864 25 1 && singleton 1250164864 7 2) &&
  ((14589 < 14644) && (14645 < 15625) && singleton 1107305560 3 0 && singleton 1107305560 10 1 && singleton 1107305560 3 2) &&
  ((14645 < 14675) && (14676 < 15625) && singleton 2688557264 4 0 && singleton 2688557264 13 1 && singleton 2688557264 4 2) &&
  ((14676 < 14754) && (14755 < 15625) && singleton 16794277 5 0 && singleton 16794277 9 1 && singleton 16794277 0 2) &&
  ((14755 < 14817) && (14818 < 15625) && singleton 33558826 1 0 && singleton 33558826 8 1 && singleton 33558826 1 2) &&
  ((14818 < 14869) && (14870 < 15625) && singleton 1630150832 4 0 && singleton 1630150832 13 1 && singleton 1630150832 4 2) &&
  ((14870 < 14871) && (14872 < 15625) && singleton 1344282704 4 0 && singleton 1344282704 13 1 && singleton 1344282704 4 2) &&
  ((14872 < 14878) && (14879 < 15625) && singleton 1073774930 1 0 && singleton 1073774930 8 1 && singleton 1073774930 1 2) &&
  ((14879 < 14957) && (14958 < 15625) && singleton 1082146976 5 0 && singleton 1082146976 14 1 && singleton 1082146976 5 2)
theorem tresidual192 : residual192 = true := by decide +kernel
def residual208 : Bool :=
  ((14958 < 15010) && (15011 < 15625) && singleton 1344290976 5 0 && singleton 1344290976 14 1 && singleton 1344290976 5 2) &&
  ((15011 < 15020) && (15021 < 15625) && singleton 3024621608 3 0 && singleton 3024621608 12 1 && singleton 3024621608 3 2) &&
  ((15021 < 15045) && (15046 < 15625) && singleton 168034562 1 0 && singleton 168034562 8 1 && singleton 168034562 1 2) &&
  ((15046 < 15387) && (15388 < 15625) && singleton 1073758506 1 0 && singleton 1073758506 8 1 && singleton 1073758506 1 2) &&
  ((15388 < 15447) && (15448 < 15625) && singleton 1209024672 5 0 && singleton 1209024672 14 1 && singleton 1209024672 5 2) &&
  ((15448 < 15510) && (15511 < 15625) && singleton 1484816706 1 0 && singleton 1484816706 8 1 && singleton 1484816706 1 2) &&
  ((15511 < 15567) && (15568 < 15625) && singleton 1207992646 1 0 && singleton 1207992646 8 1 && singleton 1207992646 1 2) &&
  ((15568 < 15569) && (15570 < 15625) && singleton 1344275530 1 0 && singleton 1344275530 10 1 && singleton 1344275530 1 2) &&
  ((15570 < 15588) && (15589 < 15625) && singleton 2181309013 4 0 && singleton 2181309013 9 1 && singleton 2181309013 0 2)
theorem tresidual208 : residual208 = true := by decide +kernel
theorem residualAll : (((residual0 && (residual16 && residual32)) && ((residual48 && residual64) && (residual80 && residual96))) && ((residual112 && (residual128 && residual144)) && ((residual160 && residual176) && (residual192 && residual208)))) = true := (andOK (andOK (andOK tresidual0 (andOK tresidual16 tresidual32)) (andOK (andOK tresidual48 tresidual64) (andOK tresidual80 tresidual96))) (andOK (andOK tresidual112 (andOK tresidual128 tresidual144)) (andOK (andOK tresidual160 tresidual176) (andOK tresidual192 tresidual208))))
#print axioms residualAll
end PRISM
