#############################################################
# Problem 0: Find base point
def GetCurveParameters():
    # Certicom secp256-k1
    # Hints: https://en.bitcoin.it/wiki/Secp256k1
    _p = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F
    _a = 0x0000000000000000000000000000000000000000000000000000000000000000
    _b = 0x0000000000000000000000000000000000000000000000000000000000000007
    _Gx = 0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798
    _Gy = 0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8
    _Gz = 0x0000000000000000000000000000000000000000000000000000000000000001
    _n = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
    _h = 0x01
    return _p, _a, _b, _Gx, _Gy, _Gz, _n, _h


#############################################################
# Problem 1: Evaluate 4G
def compute4G(G, callback_get_INFINITY):
    """Compute 4G"""

    """ Your code here """
    result = callback_get_INFINITY()
    result = G*4  
    return result


#############################################################
# Problem 2: Evaluate 5G
def compute5G(G, callback_get_INFINITY):
    """Compute 5G"""
    
    """ Your code here """
    result = callback_get_INFINITY()
    result = G*5
    return result


#############################################################
# Problem 3: Evaluate dG
# Problem 4: Double-and-Add algorithm
def double_and_add(n, point, callback_get_INFINITY):
    """Calculate n * point using the Double-and-Add algorithm."""

    """ Your code here """
    result = callback_get_INFINITY()
    num_doubles = 0
    num_additions = 0

    if n == 0:
        return result, num_doubles, num_additions
    
    if n == 1:
        result = result + point
        return result, num_doubles, num_additions
    
    bits = bin(n)[2:] #bin(n)會產生像bin(31)="0b11111" 只要真正的二進位碼"11111"
    result = point
    # 從第2個bit開始處理
    for b in bits[1:]:
        result = result.double()
        num_doubles += 1

        # 如果這個bit是1，再加上一次 point
        if b == '1':
            result = result + point
            num_additions += 1
            
            
    return result, num_doubles, num_additions


#############################################################
# Problem 5: Optimized Double-and-Add algorithm
def optimized_double_and_add(n, point, callback_get_INFINITY):
    """Optimized Double-and-Add algorithm that simplifies sequences of consecutive 1's."""

    """ Your code here """
    result = callback_get_INFINITY()
    num_doubles = 0
    num_additions = 0

    # n = 0 的特例
    if n == 0:
        return result, num_doubles, num_additions

    #產生 NAF (LSB-first)
    digits = []
    k = n
    while k > 0:
        if k & 1:
            ui = 2 - (k & 3)   # 會是 1 或 -1
            k -= ui
        else:
            ui = 0
        digits.append(ui)      # LSB 在前
        k >>= 1

    # 轉成 MSB-first
    digits = digits[::-1]

    minus_point = -point       # 這裡用一元負號，合法

    # MSB-first 掃描
    R = result
    started = False

    for d in digits:
        if not started:
            # 找到第一個非零位，用來初始化（不算 addition）
            if d == 0:
                continue
            if d == 1:
                R = point
            else:  # d == -1
                R = minus_point
            started = True
        else:
            # 每個後續 bit：先 double
            R = R.double()
            num_doubles += 1

            # 再看要不要加 P 或 -P
            if d == 1:
                R = R + point
                num_additions += 1
            elif d == -1:
                R = R + minus_point
                num_additions += 1

    return R, num_doubles, num_additions


#############################################################
# Problem 6: Sign a Bitcoin transaction with a random k and private key d
def sign_transaction(private_key, hashID, callback_getG, callback_get_n, callback_randint):
    """Sign a bitcoin transaction using the private key."""

    """ Your code here """
    G = callback_getG()
    n = callback_get_n()
    #signature = callback_randint()
    
    #把 hashID 轉成整數並縮到 mod n
    z = int(hashID, 16) % n
    
    # 隨機選一個 nonce k
    k = callback_randint(1, n - 1)
    
    #算曲線點
    R = k * G
    r = R.x() % n
    
    k_inv = pow(k, -1, n)
    signature = (k_inv * (z + r * private_key)) % n

    return (r,signature)


##############################################################
# Step 7: Verify the digital signature with the public key Q
def verify_signature(public_key, hashID, signature, callback_getG, callback_get_n, callback_get_INFINITY):
    """Verify the digital signature."""

    """ Your code here """
    G = callback_getG()
    n = callback_get_n()
    infinity_point = callback_get_INFINITY()
    
    r, s = signature

    # 1. r, s 必須在 [1, n-1]
    if not (1 <= r < n and 1 <= s < n):
        return False

    # 2. 將 hash 轉為整數並 mod n
    z = int(hashID, 16) % n

    # 3. 計算 s 的乘法反元素 w = s^{-1} (mod n)
    try:
        w = pow(s, -1, n)
    except ValueError:
        # 無法求反元素，視為驗證失敗
        return False

    # 4. u1 = z * w mod n, u2 = r * w mod n
    u1 = (z * w) % n
    u2 = (r * w) % n

    # 5. X = u1 * G + u2 * Q
    X = u1 * G + u2 * public_key

    # 若得到的是無限遠點，簽章無效
    if X == infinity_point:
        return False

    # 6. v = X.x mod n
    v = X.x() % n
    
    is_valid_signature = v == r

    return is_valid_signature
