// Exact inner-product retrieval for small CPU catalogues. Input is a batch, then the video matrix.
#include <algorithm>
#include <iostream>
#include <numeric>
#include <vector>

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    int batch, count, dim, k;
    if (!(std::cin >> batch >> count >> dim >> k) || k < 1 || k > count ||
        count > 100000 || batch < 1 || batch > 10000 || dim < 1 || dim > 256) return 1;
    std::vector<double> users(batch * dim), videos(count * dim), scores(count);
    for (double &x : users) if (!(std::cin >> x)) return 2;
    for (double &x : videos) if (!(std::cin >> x)) return 2;
    std::vector<int> ids(count);
    std::iota(ids.begin(), ids.end(), 0);
    for (int row = 0; row < batch; ++row) {
        for (int i = 0; i < count; ++i)
            scores[i] = std::inner_product(users.begin() + row*dim, users.begin() + (row+1)*dim,
                                           videos.begin() + i*dim, 0.0);
        std::partial_sort(ids.begin(), ids.begin()+k, ids.end(), [&](int i,int j) {
            return scores[i] == scores[j] ? i < j : scores[i] > scores[j];
        });
        for (int j = 0; j < k; ++j) std::cout << ids[j] << (j+1==k ? '\n' : ' ');
    }
    return 0;
}
