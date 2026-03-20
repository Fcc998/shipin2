import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime, timedelta

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

np.random.seed(42)

def generate_sample_data(n_records=1000):
    categories = ['生活', '知识', '娱乐', '科技', '美食']
    users = [f'user_{i}' for i in range(1, 101)]
    videos = [f'video_{i}' for i in range(1, 201)]
    
    data = {
        '用户ID': np.random.choice(users, n_records),
        '视频ID': np.random.choice(videos, n_records),
        '观看时长': np.random.exponential(scale=30, size=n_records).astype(int),
        '完播状态': np.random.choice(['是', '否'], n_records, p=[0.4, 0.6]),
        '发布时间': pd.date_range(start='2024-01-01', periods=n_records, freq='h'),
        '视频类别': np.random.choice(categories, n_records, p=[0.25, 0.2, 0.3, 0.15, 0.1])
    }
    
    df = pd.DataFrame(data)
    df.loc[df['观看时长'] < 3, '完播状态'] = '否'
    
    return df

def filter_invalid_views(df, min_duration=3):
    """
    过滤无效观看记录
    无效观看定义：观看时长 < min_duration 秒
    """
    print("=" * 50)
    print("【数据处理：过滤无效观看】")
    print("=" * 50)
    
    total_records = len(df)
    invalid_mask = df['观看时长'] < min_duration
    invalid_count = invalid_mask.sum()
    valid_count = total_records - invalid_count
    
    print(f"原始记录总数：{total_records}")
    print(f"无效观看记录（观看时长 < {min_duration}秒）：{invalid_count}")
    print(f"有效观看记录：{valid_count}")
    print(f"无效观看占比：{invalid_count/total_records*100:.2f}%")
    
    valid_df = df[~invalid_mask].copy()
    
    return valid_df

def calculate_completion_rate_by_category(df):
    """
    按类别聚合，计算各类别视频的平均完播率
    """
    print("\n" + "=" * 50)
    print("【数据处理：各类别视频平均完播率】")
    print("=" * 50)
    
    df['完播标记'] = (df['完播状态'] == '是').astype(int)
    
    category_stats = df.groupby('视频类别').agg({
        '完播标记': ['sum', 'count'],
        '观看时长': 'mean'
    }).round(2)
    
    category_stats.columns = ['完播次数', '总观看次数', '平均观看时长']
    category_stats['平均完播率'] = (category_stats['完播次数'] / category_stats['总观看次数'] * 100).round(2)
    category_stats = category_stats.sort_values('平均完播率', ascending=False)
    
    print(category_stats)
    
    return category_stats

def calculate_daily_metrics(df):
    """
    计算每日新增播放量及周环比变化
    """
    print("\n" + "=" * 50)
    print("【统计分析：每日新增播放量及周环比变化】")
    print("=" * 50)
    
    df['日期'] = df['发布时间'].dt.date
    
    daily_stats = df.groupby('日期').size().reset_index(name='播放量')
    daily_stats['日期'] = pd.to_datetime(daily_stats['日期'])
    daily_stats = daily_stats.sort_values('日期')
    
    daily_stats['上周同期播放量'] = daily_stats['播放量'].shift(7)
    daily_stats['周环比变化'] = ((daily_stats['播放量'] - daily_stats['上周同期播放量']) 
                                / daily_stats['上周同期播放量'] * 100).round(2)
    
    print("\n近14天播放量统计：")
    print(daily_stats.tail(14).to_string(index=False))
    
    return daily_stats

def analyze_completion_duration_correlation(df):
    """
    分析完播率与视频时长之间的相关性
    """
    print("\n" + "=" * 50)
    print("【统计分析：完播率与视频时长的相关性分析】")
    print("=" * 50)
    
    print("""
分析思路：

1. 数据准备：
   - 将观看时长进行分箱处理（如：0-10秒、10-30秒、30-60秒、60-120秒、>120秒）
   - 计算每个时长区间的完播率

2. 相关性计算方法：
   - 方法一：皮尔逊相关系数
     * 计算观看时长（连续变量）与完播标记（0/1二元变量）的相关系数
     * 适用于线性关系判断
   
   - 方法二：斯皮尔曼等级相关系数
     * 适用于非线性单调关系
     * 对异常值更稳健
   
   - 方法三：分组对比分析
     * 将视频按时长分组，比较各组完播率差异

3. 分析步骤：
   Step 1: 绘制散点图，观察数据分布趋势
   Step 2: 计算相关系数，量化相关程度
   Step 3: 进行显著性检验（p值）
   Step 4: 分组分析，识别最佳时长区间

4. 预期结论方向：
   - 短视频（<60秒）：可能完播率较高
   - 中等时长（60-180秒）：完播率可能下降
   - 长视频（>180秒）：完播率可能显著下降

5. 业务建议：
   - 根据分析结果确定最佳视频时长范围
   - 针对不同类别制定差异化时长策略
""")

    df['完播标记'] = (df['完播状态'] == '是').astype(int)
    
    bins = [0, 10, 30, 60, 120, float('inf')]
    labels = ['0-10秒', '10-30秒', '30-60秒', '60-120秒', '>120秒']
    df['时长区间'] = pd.cut(df['观看时长'], bins=bins, labels=labels)
    
    duration_completion = df.groupby('时长区间').agg({
        '完播标记': ['sum', 'count']
    })
    duration_completion.columns = ['完播次数', '总次数']
    duration_completion['完播率'] = (duration_completion['完播次数'] / duration_completion['总次数'] * 100).round(2)
    
    print("\n各时长区间完播率：")
    print(duration_completion)
    
    correlation = df['观看时长'].corr(df['完播标记'])
    print(f"\n观看时长与完播率的皮尔逊相关系数：{correlation:.4f}")
    
    return correlation

def create_visualization(daily_stats, category_stats):
    """
    创建可视化图表：折线图 + 堆叠柱状图组合
    """
    print("\n" + "=" * 50)
    print("【可视化：创建折线图 + 堆叠柱状图】")
    print("=" * 50)
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
    
    ax1.plot(daily_stats['日期'], daily_stats['播放量'], 
             marker='o', linewidth=2, markersize=4, color='#2E86AB', label='每日播放量')
    ax1.set_xlabel('日期', fontsize=12)
    ax1.set_ylabel('播放量', fontsize=12)
    ax1.set_title('每日新增播放量趋势', fontsize=14, fontweight='bold')
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
    ax1.xaxis.set_major_locator(mdates.DayLocator(interval=3))
    plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc='upper left')
    
    ax1_twin = ax1.twinx()
    ax1_twin.plot(daily_stats['日期'], daily_stats['周环比变化'], 
                  marker='s', linewidth=2, markersize=3, color='#E94F37', 
                  linestyle='--', label='周环比变化(%)')
    ax1_twin.set_ylabel('周环比变化 (%)', fontsize=12)
    ax1_twin.axhline(y=0, color='gray', linestyle=':', alpha=0.5)
    ax1_twin.legend(loc='upper right')
    
    category_data = category_stats[['完播次数', '总观看次数']].copy()
    category_data['未完播次数'] = category_data['总观看次数'] - category_data['完播次数']
    
    x = np.arange(len(category_data))
    width = 0.6
    
    bars1 = ax2.bar(x, category_data['完播次数'], width, label='完播', color='#28A745')
    bars2 = ax2.bar(x, category_data['未完播次数'], width, bottom=category_data['完播次数'], 
                    label='未完播', color='#DC3545')
    
    ax2.set_xlabel('视频类别', fontsize=12)
    ax2.set_ylabel('观看次数', fontsize=12)
    ax2.set_title('各类别视频完播情况堆叠柱状图', fontsize=14, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(category_data.index)
    ax2.legend(loc='upper right')
    
    for i, (idx, row) in enumerate(category_stats.iterrows()):
        ax2.annotate(f'{row["平均完播率"]:.1f}%', 
                    xy=(i, row['总观看次数']),
                    ha='center', va='bottom',
                    fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('video_analysis_visualization.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("可视化图表已保存为：video_analysis_visualization.png")

def main():
    print("短视频平台数据分析报告")
    print("=" * 60)
    
    df = generate_sample_data(2000)
    print(f"生成模拟数据：{len(df)} 条记录")
    
    valid_df = filter_invalid_views(df, min_duration=3)
    
    category_stats = calculate_completion_rate_by_category(valid_df)
    
    daily_stats = calculate_daily_metrics(df)
    
    correlation = analyze_completion_duration_correlation(valid_df)
    
    create_visualization(daily_stats, category_stats)
    
    print("\n" + "=" * 60)
    print("分析完成！")

if __name__ == '__main__':
    main()
