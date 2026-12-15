#import <Foundation/Foundation.h>
NS_ASSUME_NONNULL_BEGIN
NSString * _Nullable VSDecode(const float *samples, int count, BOOL hindi);
NSData * _Nullable VSSynthesize(NSString *words, BOOL hindi);
NS_ASSUME_NONNULL_END
