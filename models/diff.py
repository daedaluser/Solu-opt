import torch, math
import torch.nn.functional as F
from torch import nn
from tqdm import tqdm 
AA_VOCAB = 33          # ESM-2 词表大小（含特殊符）
MASK_ID  = 32          # <mask>

class MaskedDiffusion(nn.Module):               # ← 继承 nn.Module
    def __init__(self, denoiser: nn.Module,
                 num_timesteps=100,
                 beta_schedule='linear',
                 beta_max=0.35,
                 mask_id=32,
                 pad_id=1,
                 loss_mask_only=True,
                 denoiser2=None):
        super().__init__()                      # ← 必须调用
        # 把你的 ForwardDiffusion 功能搬进来
        self.T = num_timesteps
        self.mask_id = mask_id
        self.pad_id = pad_id
        self.loss_mask_only = loss_mask_only
        self.model = denoiser   
        if denoiser2 != None:
            self.model2 = denoiser2
        self.vocab = 33 
        self.beta_max = beta_max
        # 注册子模块

        # ---------- schedule 初始化 ----------
        if beta_schedule == 'linear':
            betas = torch.linspace(1e-4, self.beta_max, num_timesteps)
        else:  # cosine
            betas = torch.cos(torch.linspace(0, math.pi, num_timesteps)) * self.beta_max + 1e-4
        # 2. 一次性注册 buffer（不要先 None 再填）
        self.register_buffer('betas', betas)
        self.register_buffer('mask_prob', betas.clone())  # 掩码扩散直接复用 betas
        # 其余 buffer 同理注册……（略）

        # ================== 小工具：注册 buffer 防止 cuda/cpu 漂移 ==================
    def register_buffer(self, name, tensor):
        setattr(self, name, tensor.contiguous())

    def q_sample(self, x0, t, noise=None, mode='mask'):
        """
        x0  : [B, L]  long   ESM-2 token-id 序列
        t   : [B,]    long   时间步
        mode: str      'uniform' | 'mask'
        return: [B, L] long  加噪后的离散序列
        """
        if mode == 'mask':
            return self._q_sample_mask(x0, t, noise)
        return self._q_sample_uniform(x0, t, noise)

    # ----------------- ① 均匀扩散（原逻辑） -----------------
    def _q_sample_uniform(self, x0, t, noise=None):
        if noise is None:
            noise = torch.rand_like(x0.float())
        sqrt_alphas_cumprod_t = self.alphas_cumprod[t].sqrt().unsqueeze(1)
        sqrt_one_minus_cumprod_t = (1 - self.alphas_cumprod[t]).sqrt().unsqueeze(1)
        x_noisy = sqrt_alphas_cumprod_t * x0 + sqrt_one_minus_cumprod_t * noise
        return x_noisy.long().clamp(0, AA_VOCAB - 1)

    # ----------------- ② 掩码扩散（新增） -----------------
    def _q_sample_mask(self, x0, t, noise=None):
        """
        每一步以 mask_prob[t] 把 token 原地变成 <mask>，其余不动
        """
        B, L = x0.shape
        device = x0.device
        if noise is None:
            noise = torch.rand(B, L, device=device)
        # print(self.mask_prob.device)
        # print(t.mask_prob.device)
        mask_prob = self.mask_prob.to(device)
        mask_prob_t = mask_prob[t].view(B, 1)        # [B,1]
        mask_flag = noise < mask_prob_t                     # [B,L]  bool

        # 关键：保护 pad 位置不被 mask
        pad_mask = (x0 == self.pad_id)
        mask_flag = mask_flag & ~pad_mask

        xt = x0.clone()
        xt[mask_flag] = self.mask_id
        return xt

    


    # -------------------- 训练：单步 --------------------
    def training_loss(self, x0, struct, solu):
        """
        x0     : [B, L]      干净氨基酸序列
        struct : [B, L]      二级结构标签
        solu   : [B]         溶解度值
        return : 标量损失
        """
        B, L = x0.shape
        device = x0.device
        t = torch.randint(0, self.T, (B,), device=device)   # 随机时间步
        x_t = self.q_sample(x0, t, mode='mask')             # 前向加噪

        # one-hot 输入给 PGv3
        x_t_oh = F.one_hot(x_t, AA_VOCAB).float()           # [B, L, 33]
        logits = self.model(x_t_oh, struct, t, solu) # [B, L, 33]

        # 标签：用干净序列
        logp = F.log_softmax(logits, dim=-1)
        nll = -logp.gather(-1, x0.unsqueeze(-1)).squeeze(-1)  # [B, L]

        # logp输出 logits：每个位置对 33 类氨基酸的未归一化分数。

        if self.loss_mask_only:
            mask_pos = (x_t == self.mask_id)                  # 只在 MASK 位置算
            nll = nll.where(mask_pos, torch.zeros_like(nll))
            loss = nll.sum() / mask_pos.sum().clamp(min=1)
        else:
            loss = nll.mean()
        return loss
    
    
    def mask_logits(self,logits, allow_mask=False):
        """
        logits: [B, L, 33]
        allow_mask: True  → 允许采样 mask（中间步）
                    False → 不允许采样 mask（最后一步）
        return:  masked logits 同形状
        """
        # 先定义氨基酸维度白名单
        AA_DIMS = torch.arange(4, 24, device=logits.device)  # 假设 4~32 是 20 种氨基酸 + 特殊氨基酸
        
        logits = logits.clone()
        # 1. 把所有非氨基酸维度置 −∞
        special_mask = torch.ones_like(logits, dtype=torch.bool)
        special_mask[:, :, AA_DIMS] = False          # AA 维度保留
        if not allow_mask:
            special_mask[:, :, self.mask_id] = False      # 最后一步连 mask 也禁止
        logits = logits.masked_fill(special_mask, float('-inf'))
        return logits
    
    
    def optimize(self, 
            x_wt, 
            struct, 
            solu, 
            num_steps=70, 
            temperature=1.0,
            alpha_max=0.3,
            remask_schedule='linear',
            decode_k=None,
            use_random_mask_init=True,
            init_mask_ratio=0.7):
        """
        Inpainting模式的肽链优化：只优化前向扩散被mask的位置
        
        参数:
            x_wt: [B, L] 野生型序列token
            struct: [B, L] 二级结构约束
            solu: [B] 目标溶解度
            num_steps: 扩散步数
            temperature: 采样温度
            alpha_max: 重掩码概率最大值
            remask_schedule: 'cosine' | 'linear' | 自定义tensor
            decode_k: 每步最多解码的top-k位置数. None表示全部解码
            use_random_mask_init: 是否用q_sample随机初始化mask
            init_mask_ratio: 初始mask比例（仅当use_random_mask_init=True时有效）
        """
        B, L = x_wt.shape
        device = x_wt.device
        expanded_schedule = self.mask_prob.unsqueeze(0).to(device)   # 显式移动
        


        if use_random_mask_init:
            # 根据init_mask_ratio动态计算时间步
            init_timestep = int((init_mask_ratio/self.beta_max) * (self.T-1))
            t_init = torch.full((B,), init_timestep, device=device, dtype=torch.long)
            
            # 前向加噪：在x_wt上应用mask
            x_t = self.q_sample(x_wt, t_init, mode='mask')
        else:
            # 传统模式：全部mask（从头生成）
            t_init = torch.full((B,), self.T-1, device=device, dtype=torch.long)
            
            # 前向加噪：在x_wt上应用mask
            x_t = self.q_sample(x_wt, t_init, mode='mask')

        # 记录关键位置
        original_mask_pos = (x_t == self.mask_id)  # 原始mask位置（永不改变）
        pad_pos = (x_wt == self.pad_id)
        optimize_domain = original_mask_pos & ~pad_pos
        
        # ========== 2. 定义重掩码概率调度 ==========
        if isinstance(remask_schedule, str):
            if remask_schedule == 'cosine':
                ts = torch.linspace(0, math.pi, num_steps, device=device)
                remask_probs = alpha_max * (1 + torch.cos(ts)) / 2  # 降到0
            elif remask_schedule == 'linear':
                remask_probs = torch.linspace(alpha_max, 0.0, num_steps, device=device)
            else:
                raise ValueError(f"Unknown remask_schedule: {remask_schedule}")
        else:
            remask_probs = remask_schedule.to(device)
        remask_probs = remask_probs.clamp(0.0, 1.0)
        
        # ========== 3. 反向迭代去噪 ==========
        for step_idx in range(num_steps - 1, -1, -1):
            # ---- 动态计算实际mask比例，匹配到最接近的t ----
            current_mask_count = (x_t == self.mask_id).sum(dim=1).float()  # [B]
            total_optimize_positions = optimize_domain.sum(dim=1).float()    # [B]
            
            # 避免除零：如果全部解码完，跳到t=0
            actual_mask_ratio = torch.where(
                total_optimize_positions > 0,
                current_mask_count / total_optimize_positions,
                torch.zeros_like(current_mask_count)
            )
            
            # 在预定义的mask_prob中找到最接近的t
            # self.mask_prob: [T] 从0到~0.15的递增序列（或cosine）
            # 我们需要找到与actual_mask_ratio最接近的timestep
            expanded_ratio = actual_mask_ratio.unsqueeze(1).to(device)   # [B, 1]
            # expanded_schedule = self.mask_prob.to(device).unsqueeze(0)    # [1, T]
            
            # 计算距离，找最小值索引
            distance = torch.abs(expanded_ratio - expanded_schedule)  # [B, T]
            t_matched = torch.argmin(distance, dim=1).long()        # [B]
            
            # 边界保护：确保在有效范围内
            t_matched = torch.clamp(t_matched, 0, self.T - 1)
            
            # 模型预测
            x_t_oh = F.one_hot(x_t, self.vocab).float()
            with torch.no_grad():
                logits = self.model(x_t_oh, struct, t_matched, solu)
                
            # 温度缩放 & mask约束（允许采样mask）
            logits = logits / temperature
            logits = self.mask_logits(logits, allow_mask=(step_idx > 0))
            
            # 采样策略
            probs = F.softmax(logits, dim=-1)
            
            if decode_k is not None and step_idx > 0:
                # 部分解码：只在optimize_domain中选择最置信的k个
                confidences, _ = probs.max(dim=-1)
                confidences = confidences.masked_fill(~optimize_domain, -1.0)
                
                # 按样本分别取 top-k，避免跨样本索引错误
                decode_mask = torch.zeros_like(optimize_domain)
                for b in range(B):
                    sample_conf = confidences[b]
                    k_actual = min(decode_k, optimize_domain[b].sum().item())
                    if k_actual > 0:
                        _, topk_idx = torch.topk(sample_conf, k=k_actual)
                        decode_mask[b, topk_idx] = True
            else:
                # 全部解码：解码所有optimize_domain位置
                decode_mask = optimize_domain
            
            # 采样下一步状态
            x_prev = torch.multinomial(probs.view(-1, self.vocab), num_samples=1).view(B, L)
            
            # 只更新解码位置，其余保持原值
            x_t = torch.where(decode_mask, x_prev, x_t)
            
            # 4. 重掩码机制：在已解码位置中按概率重新掩码
            if step_idx > 0:
                remask_prob = remask_probs[step_idx]
                # 找出已解码且属于原始mask区域的位置
                decoded_positions = (x_t != self.mask_id) & optimize_domain
                remask_flag = torch.rand(B, L, device=device) < remask_prob
                remask_flag = remask_flag & decoded_positions
                
                # 执行重掩码
                x_t = torch.where(remask_flag, torch.full_like(x_t, self.mask_id), x_t)
            
            # 5. 强制约束：
            #    - padding位置保持pad
            #    - 非mask区域保持野生型
            x_t = torch.where(pad_pos, torch.full_like(x_t, self.pad_id), x_t)  # 保pad
            x_t = torch.where(original_mask_pos, x_t, x_wt)  # 保非mask区域
        
        return x_t
    

    def comparative_optimize(self, 
                x_wt, 
                struct, 
                solu, 
                num_steps=70, 
                temperature=1.0,
                alpha_max=0.3,
                remask_schedule='linear',
                decode_k=None,
                use_random_mask_init=True,
                init_mask_ratio=0.7):
            """
            Inpainting模式的肽链优化：只优化前向扩散被mask的位置
            
            参数:
                x_wt: [B, L] 野生型序列token
                struct: [B, L] 二级结构约束
                solu: [B] 目标溶解度
                num_steps: 扩散步数
                temperature: 采样温度
                alpha_max: 重掩码概率最大值
                remask_schedule: 'cosine' | 'linear' | 自定义tensor
                decode_k: 每步最多解码的top-k位置数. None表示全部解码
                use_random_mask_init: 是否用q_sample随机初始化mask
                init_mask_ratio: 初始mask比例（仅当use_random_mask_init=True时有效）
            """
            B, L = x_wt.shape
            device = x_wt.device
            expanded_schedule = self.mask_prob.unsqueeze(0).to(device)   # 显式移动
            


            if use_random_mask_init:
                # 根据init_mask_ratio动态计算时间步
                init_timestep = int((init_mask_ratio/self.beta_max) * (self.T-1))
                t_init = torch.full((B,), init_timestep, device=device, dtype=torch.long)
                
                # 前向加噪：在x_wt上应用mask
                x_t = self.q_sample(x_wt, t_init, mode='mask')
            else:
                # 传统模式：全部mask（从头生成）
                t_init = torch.full((B,), self.T-1, device=device, dtype=torch.long)
                
                # 前向加噪：在x_wt上应用mask
                x_t = self.q_sample(x_wt, t_init, mode='mask')

            # 记录关键位置
            original_mask_pos = (x_t == self.mask_id)  # 原始mask位置（永不改变）
            pad_pos = (x_wt == self.pad_id)
            optimize_domain = original_mask_pos & ~pad_pos

            # ========== 新增：生成均匀采样基线序列 ==========
            # 在optimize_domain位置（mask且非pad）进行20种氨基酸（4-23）均匀采样
            x_base = x_t.clone()
            # 生成随机索引：4到23（包含4，不包含24）
            uniform_samples = torch.randint(4, 24, (B, L), device=device)
            # 只在optimize_domain位置替换为均匀采样值
            x_base = torch.where(optimize_domain, uniform_samples, x_base)
            
            # ========== 2. 定义重掩码概率调度 ==========
            if isinstance(remask_schedule, str):
                if remask_schedule == 'cosine':
                    ts = torch.linspace(0, math.pi, num_steps, device=device)
                    remask_probs = alpha_max * (1 + torch.cos(ts)) / 2  # 降到0
                elif remask_schedule == 'linear':
                    remask_probs = torch.linspace(alpha_max, 0.0, num_steps, device=device)
                else:
                    raise ValueError(f"Unknown remask_schedule: {remask_schedule}")
            else:
                remask_probs = remask_schedule.to(device)
            remask_probs = remask_probs.clamp(0.0, 1.0)
            
            # ========== 3. 反向迭代去噪 ==========
            for step_idx in range(num_steps - 1, -1, -1):
                # ---- 动态计算实际mask比例，匹配到最接近的t ----
                current_mask_count = (x_t == self.mask_id).sum(dim=1).float()  # [B]
                total_optimize_positions = optimize_domain.sum(dim=1).float()    # [B]
                
                # 避免除零：如果全部解码完，跳到t=0
                actual_mask_ratio = torch.where(
                    total_optimize_positions > 0,
                    current_mask_count / total_optimize_positions,
                    torch.zeros_like(current_mask_count)
                )
                
                # 在预定义的mask_prob中找到最接近的t
                # self.mask_prob: [T] 从0到~0.15的递增序列（或cosine）
                # 我们需要找到与actual_mask_ratio最接近的timestep
                expanded_ratio = actual_mask_ratio.unsqueeze(1).to(device)   # [B, 1]
                # expanded_schedule = self.mask_prob.to(device).unsqueeze(0)    # [1, T]
                
                # 计算距离，找最小值索引
                distance = torch.abs(expanded_ratio - expanded_schedule)  # [B, T]
                t_matched = torch.argmin(distance, dim=1).long()        # [B]
                
                # 边界保护：确保在有效范围内
                t_matched = torch.clamp(t_matched, 0, self.T - 1)
                
                # 模型预测
                x_t_oh = F.one_hot(x_t, self.vocab).float()
                with torch.no_grad():
                    logits = self.model(x_t_oh, struct, t_matched, solu)
                    
                # 温度缩放 & mask约束（允许采样mask）
                logits = logits / temperature
                logits = self.mask_logits(logits, allow_mask=(step_idx > 0))
                
                # 采样策略
                probs = F.softmax(logits, dim=-1)
                
                if decode_k is not None and step_idx > 0:
                    # 部分解码：只在optimize_domain中选择最置信的k个
                    confidences, _ = probs.max(dim=-1)
                    confidences = confidences.masked_fill(~optimize_domain, -1.0)
                    
                    # 按样本分别取 top-k，避免跨样本索引错误
                    decode_mask = torch.zeros_like(optimize_domain)
                    for b in range(B):
                        sample_conf = confidences[b]
                        k_actual = min(decode_k, optimize_domain[b].sum().item())
                        if k_actual > 0:
                            _, topk_idx = torch.topk(sample_conf, k=k_actual)
                            decode_mask[b, topk_idx] = True
                else:
                    # 全部解码：解码所有optimize_domain位置
                    decode_mask = optimize_domain
                
                # 采样下一步状态
                x_prev = torch.multinomial(probs.view(-1, self.vocab), num_samples=1).view(B, L)
                
                # 只更新解码位置，其余保持原值
                x_t = torch.where(decode_mask, x_prev, x_t)
                
                # 4. 重掩码机制：在已解码位置中按概率重新掩码
                if step_idx > 0:
                    remask_prob = remask_probs[step_idx]
                    # 找出已解码且属于原始mask区域的位置
                    decoded_positions = (x_t != self.mask_id) & optimize_domain
                    remask_flag = torch.rand(B, L, device=device) < remask_prob
                    remask_flag = remask_flag & decoded_positions
                    
                    # 执行重掩码
                    x_t = torch.where(remask_flag, torch.full_like(x_t, self.mask_id), x_t)
                
                # 5. 强制约束：
                #    - padding位置保持pad
                #    - 非mask区域保持野生型
                x_t = torch.where(pad_pos, torch.full_like(x_t, self.pad_id), x_t)  # 保pad
                x_t = torch.where(original_mask_pos, x_t, x_wt)  # 保非mask区域
            
            return x_t, x_base
    
    def comparative_optimize_pre_and_ppo(self, 
                x_wt, 
                struct, 
                solu, 
                num_steps=70, 
                temperature=1.0,
                alpha_max=0.3,
                remask_schedule='linear',
                decode_k=None,
                use_random_mask_init=True,
                init_mask_ratio=0.7):
            """
            Inpainting模式的肽链优化：只优化前向扩散被mask的位置
            
            参数:
                x_wt: [B, L] 野生型序列token
                struct: [B, L] 二级结构约束
                solu: [B] 目标溶解度
                num_steps: 扩散步数
                temperature: 采样温度
                alpha_max: 重掩码概率最大值
                remask_schedule: 'cosine' | 'linear' | 自定义tensor
                decode_k: 每步最多解码的top-k位置数. None表示全部解码
                use_random_mask_init: 是否用q_sample随机初始化mask
                init_mask_ratio: 初始mask比例（仅当use_random_mask_init=True时有效）
            """
            B, L = x_wt.shape
            device = x_wt.device
            expanded_schedule = self.mask_prob.unsqueeze(0).to(device)   # 显式移动
            


            if use_random_mask_init:
                # 根据init_mask_ratio动态计算时间步
                init_timestep = int((init_mask_ratio/self.beta_max) * (self.T-1))
                t_init = torch.full((B,), init_timestep, device=device, dtype=torch.long)
                
                # 前向加噪：在x_wt上应用mask
                x_t = self.q_sample(x_wt, t_init, mode='mask')
            else:
                # 传统模式：全部mask（从头生成）
                t_init = torch.full((B,), self.T-1, device=device, dtype=torch.long)
                
                # 前向加噪：在x_wt上应用mask
                x_t = self.q_sample(x_wt, t_init, mode='mask')

            # 记录关键位置
            original_mask_pos = (x_t == self.mask_id)  # 原始mask位置（永不改变）
            pad_pos = (x_wt == self.pad_id)
            optimize_domain = original_mask_pos & ~pad_pos

            # ========== 新增：生成均匀采样基线序列 ==========
            # 在optimize_domain位置（mask且非pad）进行20种氨基酸（4-23）均匀采样
            x_base = x_t.clone()
            x_ppo = x_t.clone()
            # 生成随机索引：4到23（包含4，不包含24）
            uniform_samples = torch.randint(4, 24, (B, L), device=device)
            # 只在optimize_domain位置替换为均匀采样值
            x_base = torch.where(optimize_domain, uniform_samples, x_base)
            
            # ========== 2. 定义重掩码概率调度 ==========
            if isinstance(remask_schedule, str):
                if remask_schedule == 'cosine':
                    ts = torch.linspace(0, math.pi, num_steps, device=device)
                    remask_probs = alpha_max * (1 + torch.cos(ts)) / 2  # 降到0
                elif remask_schedule == 'linear':
                    remask_probs = torch.linspace(alpha_max, 0.0, num_steps, device=device)
                else:
                    raise ValueError(f"Unknown remask_schedule: {remask_schedule}")
            else:
                remask_probs = remask_schedule.to(device)
            remask_probs = remask_probs.clamp(0.0, 1.0)
            
            # ========== 3. 反向迭代去噪 ==========
            for step_idx in range(num_steps - 1, -1, -1):
                # ---- 动态计算实际mask比例，匹配到最接近的t ----
                current_mask_count = (x_t == self.mask_id).sum(dim=1).float()  # [B]
                total_optimize_positions = optimize_domain.sum(dim=1).float()    # [B]
                
                # 避免除零：如果全部解码完，跳到t=0
                actual_mask_ratio = torch.where(
                    total_optimize_positions > 0,
                    current_mask_count / total_optimize_positions,
                    torch.zeros_like(current_mask_count)
                )
                
                # 在预定义的mask_prob中找到最接近的t
                # self.mask_prob: [T] 从0到~0.15的递增序列（或cosine）
                # 我们需要找到与actual_mask_ratio最接近的timestep
                expanded_ratio = actual_mask_ratio.unsqueeze(1).to(device)   # [B, 1]
                # expanded_schedule = self.mask_prob.to(device).unsqueeze(0)    # [1, T]
                
                # 计算距离，找最小值索引
                distance = torch.abs(expanded_ratio - expanded_schedule)  # [B, T]
                t_matched = torch.argmin(distance, dim=1).long()        # [B]
                
                # 边界保护：确保在有效范围内
                t_matched = torch.clamp(t_matched, 0, self.T - 1)
                
                # 模型预测
                x_t_oh = F.one_hot(x_t, self.vocab).float()
                with torch.no_grad():
                    logits = self.model(x_t_oh, struct, t_matched, solu)
                    
                # 温度缩放 & mask约束（允许采样mask）
                logits = logits / temperature
                logits = self.mask_logits(logits, allow_mask=(step_idx > 0))
                
                # 采样策略
                probs = F.softmax(logits, dim=-1)
                
                if decode_k is not None and step_idx > 0:
                    # 部分解码：只在optimize_domain中选择最置信的k个
                    confidences, _ = probs.max(dim=-1)
                    confidences = confidences.masked_fill(~optimize_domain, -1.0)
                    
                    # 按样本分别取 top-k，避免跨样本索引错误
                    decode_mask = torch.zeros_like(optimize_domain)
                    for b in range(B):
                        sample_conf = confidences[b]
                        k_actual = min(decode_k, optimize_domain[b].sum().item())
                        if k_actual > 0:
                            _, topk_idx = torch.topk(sample_conf, k=k_actual)
                            decode_mask[b, topk_idx] = True
                else:
                    # 全部解码：解码所有optimize_domain位置
                    decode_mask = optimize_domain
                
                # 采样下一步状态
                x_prev = torch.multinomial(probs.view(-1, self.vocab), num_samples=1).view(B, L)
                
                # 只更新解码位置，其余保持原值
                x_t = torch.where(decode_mask, x_prev, x_t)
                
                # 4. 重掩码机制：在已解码位置中按概率重新掩码
                if step_idx > 0:
                    remask_prob = remask_probs[step_idx]
                    # 找出已解码且属于原始mask区域的位置
                    decoded_positions = (x_t != self.mask_id) & optimize_domain
                    remask_flag = torch.rand(B, L, device=device) < remask_prob
                    remask_flag = remask_flag & decoded_positions
                    
                    # 执行重掩码
                    x_t = torch.where(remask_flag, torch.full_like(x_t, self.mask_id), x_t)
                
                # 5. 强制约束：
                #    - padding位置保持pad
                #    - 非mask区域保持野生型
                x_t = torch.where(pad_pos, torch.full_like(x_t, self.pad_id), x_t)  # 保pad
                x_t = torch.where(original_mask_pos, x_t, x_wt)  # 保非mask区域

            # ========== 3. 反向迭代去噪 ==========
            for step_idx in range(num_steps - 1, -1, -1):
                # ---- 动态计算实际mask比例，匹配到最接近的t ----
                current_mask_count = (x_ppo == self.mask_id).sum(dim=1).float()  # [B]
                total_optimize_positions = optimize_domain.sum(dim=1).float()    # [B]
                
                # 避免除零：如果全部解码完，跳到t=0
                actual_mask_ratio = torch.where(
                    total_optimize_positions > 0,
                    current_mask_count / total_optimize_positions,
                    torch.zeros_like(current_mask_count)
                )
                
                # 在预定义的mask_prob中找到最接近的t
                # self.mask_prob: [T] 从0到~0.15的递增序列（或cosine）
                # 我们需要找到与actual_mask_ratio最接近的timestep
                expanded_ratio = actual_mask_ratio.unsqueeze(1).to(device)   # [B, 1]
                # expanded_schedule = self.mask_prob.to(device).unsqueeze(0)    # [1, T]
                
                # 计算距离，找最小值索引
                distance = torch.abs(expanded_ratio - expanded_schedule)  # [B, T]
                t_matched = torch.argmin(distance, dim=1).long()        # [B]
                
                # 边界保护：确保在有效范围内
                t_matched = torch.clamp(t_matched, 0, self.T - 1)
                
                # 模型预测
                x_t_oh = F.one_hot(x_ppo, self.vocab).float()
                with torch.no_grad():
                    logits = self.model2(x_t_oh, struct, t_matched, solu)
                    
                # 温度缩放 & mask约束（允许采样mask）
                logits = logits / temperature
                logits = self.mask_logits(logits, allow_mask=(step_idx > 0))
                
                # 采样策略
                probs = F.softmax(logits, dim=-1)
                
                if decode_k is not None and step_idx > 0:
                    # 部分解码：只在optimize_domain中选择最置信的k个
                    confidences, _ = probs.max(dim=-1)
                    confidences = confidences.masked_fill(~optimize_domain, -1.0)
                    
                    # 按样本分别取 top-k，避免跨样本索引错误
                    decode_mask = torch.zeros_like(optimize_domain)
                    for b in range(B):
                        sample_conf = confidences[b]
                        k_actual = min(decode_k, optimize_domain[b].sum().item())
                        if k_actual > 0:
                            _, topk_idx = torch.topk(sample_conf, k=k_actual)
                            decode_mask[b, topk_idx] = True
                else:
                    # 全部解码：解码所有optimize_domain位置
                    decode_mask = optimize_domain
                
                # 采样下一步状态
                x_prev = torch.multinomial(probs.view(-1, self.vocab), num_samples=1).view(B, L)
                
                # 只更新解码位置，其余保持原值
                x_ppo = torch.where(decode_mask, x_prev, x_ppo)
                
                # 4. 重掩码机制：在已解码位置中按概率重新掩码
                if step_idx > 0:
                    remask_prob = remask_probs[step_idx]
                    # 找出已解码且属于原始mask区域的位置
                    decoded_positions = (x_ppo != self.mask_id) & optimize_domain
                    remask_flag = torch.rand(B, L, device=device) < remask_prob
                    remask_flag = remask_flag & decoded_positions
                    
                    # 执行重掩码
                    x_ppo = torch.where(remask_flag, torch.full_like(x_ppo, self.mask_id), x_ppo)
                
                # 5. 强制约束：
                #    - padding位置保持pad
                #    - 非mask区域保持野生型
                x_ppo = torch.where(pad_pos, torch.full_like(x_ppo, self.pad_id), x_ppo)  # 保pad
                x_ppo = torch.where(original_mask_pos, x_ppo, x_wt)  # 保非mask区域
            
            return x_t, x_base, x_ppo


# -------------------- 简单 top-k 工具 --------------------
def top_k_sampling(probs, k=5):
    val, ind = torch.topk(probs, k, dim=-1)
    probs = torch.full_like(probs, 0.)
    probs.scatter_(-1, ind, val)
    probs /= probs.sum(dim=-1, keepdim=True)
    return probs